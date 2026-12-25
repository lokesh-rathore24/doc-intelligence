"""KB-scoped and Agent-scoped Retrieval-Augmented Generation and streaming chat service."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.callbacks import CallbackHandler, emit_callback
from doc_intelligence.config import DocIntelligenceConfig
from doc_intelligence.db.database import Database
from doc_intelligence.db.models import KnowledgeBase
from doc_intelligence.db.vector_store import BaseVectorStore
from doc_intelligence.exceptions import NotFoundError, ValidationError
from doc_intelligence.ingestion.chunking import count_units
from doc_intelligence.ingestion.embeddings import EmbeddingService
from doc_intelligence.prompts import (
    DEFAULT_SYSTEM_PROMPT,
    USER_MESSAGE_NO_CONTEXT,
    USER_MESSAGE_WITH_CONTEXT,
)
from doc_intelligence.providers.registry import ProviderRegistry
from doc_intelligence.rag.agent_runner import AgenticRAGRunner
from doc_intelligence.rag.hybrid import reciprocal_rank_fusion
from doc_intelligence.rag.reranker import BaseReranker
from doc_intelligence.rag.search import SearchService, _apply_per_doc_cap
from doc_intelligence.repositories.agent_repo import AgentRepository
from doc_intelligence.repositories.conversation_repo import ConversationRepository
from doc_intelligence.repositories.knowledge_base_repo import KnowledgeBaseRepository
from doc_intelligence.schemas import (
    ChatMessage,
    ChatResponse,
    ChatStreamChunk,
    SourceCitation,
)

logger = logging.getLogger(__name__)


def _normalize_messages(
    messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]]
) -> List[ChatMessage]:
    """Normalize a string or message list into ChatMessage objects."""
    if isinstance(messages, str):
        if not messages.strip():
            raise ValidationError("Message cannot be empty")
        return [ChatMessage(role="user", content=messages)]

    normalized: List[ChatMessage] = []
    for item in messages:
        if isinstance(item, ChatMessage):
            normalized.append(item)
        elif isinstance(item, dict):
            normalized.append(ChatMessage(**item))
        else:
            raise ValidationError(f"Unsupported message item type: {type(item)}")
    return normalized


@dataclass
class _PreparedTurn:
    knowledge_base_id: Optional[str]
    knowledge_base_ids: List[str]
    agent_id: Optional[str]
    conversation_id: str
    llm_provider: str
    llm_model: str
    llm_messages: List[Dict[str, str]]
    sources: List[SourceCitation]
    temperature: float
    max_tokens: Optional[int]
    user_query: str = ""
    is_new_conversation: bool = False
    scoped_kb_id: Optional[str] = None
    retrieval_ms: Optional[float] = None
    agentic_result: Optional[Tuple[str, Dict[str, int]]] = None
    agentic_params: Optional[Dict[str, Any]] = None


class RAGService:
    """Orchestrates KB-scoped and Agent-scoped retrieval, history, and multi-provider completions."""

    def __init__(
        self,
        *,
        config: DocIntelligenceConfig,
        database: Database,
        kb_repo: KnowledgeBaseRepository,
        agent_repo: AgentRepository,
        conv_repo: ConversationRepository,
        embedding_service: EmbeddingService,
        vector_store: BaseVectorStore,
        provider_registry: ProviderRegistry,
        search_service: Optional[SearchService] = None,
        reranker: Optional[BaseReranker] = None,
        callback_handler: Optional[CallbackHandler] = None,
    ) -> None:
        self.config = config
        self.database = database
        self.kb_repo = kb_repo
        self.agent_repo = agent_repo
        self.conv_repo = conv_repo
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.providers = provider_registry
        self.callback_handler = callback_handler
        self.search_service = search_service or SearchService(
            config=config,
            kb_repo=kb_repo,
            embedding_service=embedding_service,
            vector_store=vector_store,
            reranker=reranker,
        )
        self.agent_runner = AgenticRAGRunner(
            search_service=self.search_service,
            doc_repo=self.search_service.doc_repo,
        )

    def _build_context_and_sources(
        self, context_chunks: List[Dict[str, Any]]
    ) -> Tuple[List[str], List[SourceCitation]]:
        sections: List[str] = []
        sources: List[SourceCitation] = []
        preview_len = self.config.text_preview_length

        for idx, chunk in enumerate(context_chunks, 1):
            doc_name = chunk.get("document_filename") or "Unknown"
            chunk_idx = chunk.get("chunk_index", 0)
            chunk_meta = chunk.get("metadata") or {}
            page_num = chunk_meta.get("page_number")
            section_path = chunk_meta.get("section_path")
            chunk_text = chunk["text"].strip()

            header_bits = [f"Source: {doc_name}"]
            if page_num is not None:
                header_bits.append(f"Page {page_num}")
            if section_path:
                header_bits.append(f"Section: {section_path}")
            header_bits.append(f"Chunk {chunk_idx}")

            sections.append(
                f"--- Context [{idx}] ({', '.join(header_bits)}) ---\n{chunk_text}"
            )
            preview = (
                f"{chunk_text[:preview_len]}..."
                if len(chunk_text) > preview_len
                else chunk_text
            )
            sources.append(
                SourceCitation(
                    knowledge_base_id=chunk.get("knowledge_base_id"),
                    document_id=chunk.get("document_id"),
                    document_filename=doc_name,
                    chunk_id=chunk.get("chunk_id"),
                    chunk_index=chunk_idx,
                    page_number=page_num,
                    section_path=section_path,
                    similarity_score=chunk.get("similarity_score"),
                    text_preview=preview,
                )
            )
        return sections, sources

    def _build_llm_messages_with_count(
        self,
        *,
        system_prompt: str,
        query: str,
        history: List[Dict[str, str]],
        context_sections: List[str],
        use_knowledge_base: bool,
    ) -> Tuple[List[Dict[str, str]], int]:
        limit = self.config.conversation_history_limit
        recent = (
            history[-limit:]
            if limit > 0 and len(history) > limit
            else ([] if limit == 0 else list(history))
        )
        clean_history = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in recent
            if msg.get("role") and msg.get("content") is not None
        ]
        # Avoid starting trimmed history on an orphaned assistant message
        while clean_history and clean_history[0]["role"] == "assistant":
            clean_history.pop(0)
        active_sections = list(context_sections)

        def _assemble(
            hist: List[Dict[str, str]], secs: List[str]
        ) -> List[Dict[str, str]]:
            msgs: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
            msgs.extend(hist)
            if use_knowledge_base:
                if secs:
                    user_content = USER_MESSAGE_WITH_CONTEXT.format(
                        context_text="\n\n".join(secs),
                        query=query,
                    )
                else:
                    user_content = USER_MESSAGE_NO_CONTEXT.format(query=query)
            else:
                user_content = query
            msgs.append({"role": "user", "content": user_content})
            return msgs

        def _total_tokens(msgs: List[Dict[str, str]]) -> int:
            return sum(count_units(m["content"], unit="tokens") + 4 for m in msgs)

        budget = self.config.max_context_tokens
        assembled = _assemble(clean_history, active_sections)
        if budget is not None:
            while clean_history and _total_tokens(assembled) > budget:
                clean_history.pop(0)
                while clean_history and clean_history[0]["role"] == "assistant":
                    clean_history.pop(0)
                assembled = _assemble(clean_history, active_sections)
            while len(active_sections) > 1 and _total_tokens(assembled) > budget:
                active_sections.pop()
                assembled = _assemble(clean_history, active_sections)
            if len(active_sections) == 1 and _total_tokens(assembled) > budget:
                # Trim the single remaining section to respect max_context_tokens
                overhead = _total_tokens(_assemble(clean_history, []))
                allowed_ctx_tokens = max(64, budget - overhead)
                char_cap = max(128, allowed_ctx_tokens * 3)
                active_sections[0] = active_sections[0][:char_cap].rstrip()
                assembled = _assemble(clean_history, active_sections)

        return assembled, len(active_sections)

    def _build_llm_messages(
        self,
        *,
        system_prompt: str,
        query: str,
        history: List[Dict[str, str]],
        context_sections: List[str],
        use_knowledge_base: bool,
    ) -> List[Dict[str, str]]:
        assembled, _ = self._build_llm_messages_with_count(
            system_prompt=system_prompt,
            query=query,
            history=history,
            context_sections=context_sections,
            use_knowledge_base=use_knowledge_base,
        )
        return assembled

    async def _rewrite_query_with_history(
        self,
        *,
        query: str,
        history: List[Dict[str, str]],
        provider_name: str,
        model_name: str,
    ) -> str:
        """Condense a follow-up user turn with prior history into a standalone search query."""
        if not history:
            return query
        recent = history[-4:]
        hist_text = "\n".join(
            f"{m['role'].capitalize()}: {m['content'][:400]}" for m in recent
        )
        try:
            backend = self.providers.get(provider_name)
            rewritten, _ = await backend.chat_complete(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Rewrite the user's latest question into a standalone search query "
                            "incorporating necessary context from the conversation history. "
                            "Output ONLY the rewritten query text."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"History:\n{hist_text}\n\nLatest Question: {query}",
                    },
                ],
                temperature=0.0,
                max_tokens=128,
            )
            cleaned = rewritten.strip().strip('"')
            if cleaned:
                logger.debug("Rewrote query '%s' -> '%s'", query[:60], cleaned[:60])
                return cleaned
        except Exception as exc:
            logger.warning("Query rewrite failed, using original query: %s", exc)
        return query

    async def _retrieve_across_kbs(
        self,
        session: AsyncSession,
        *,
        kbs: Sequence[KnowledgeBase],
        query: str,
        limit: int,
        min_score: float,
        max_per_document: Optional[int],
        filters: Optional[Dict[str, Any]],
        search_mode: Optional[str] = None,
        rerank: Optional[bool] = None,
        expand_neighbors: int = 0,
    ) -> List[Dict[str, Any]]:
        """Retrieve and fuse top chunks across one or more Knowledge Bases via RRF."""
        if not kbs:
            return []

        eff_mode = (search_mode or self.config.default_search_mode).strip().lower()
        kb_ids = [kb.id for kb in kbs]
        await emit_callback(
            self.callback_handler,
            "on_retrieval_start",
            kb_ids=kb_ids,
            query=query,
            search_mode=eff_mode,
        )
        t0 = time.perf_counter()
        query_vecs_by_key: Dict[Tuple[str, str], np.ndarray] = {}
        per_kb_lists: List[List[Dict[str, Any]]] = []

        for kb in kbs:
            q_vec: Optional[np.ndarray] = None
            if eff_mode != "keyword":
                emb_key = (kb.embedding_provider, kb.embedding_model)
                q_vec = query_vecs_by_key.get(emb_key)
                if q_vec is None:
                    raw_vec = await self.embedding_service.generate_embedding(
                        query, model=kb.embedding_model, provider=kb.embedding_provider
                    )
                    q_vec = np.asarray(raw_vec, dtype=np.float32)
                    query_vecs_by_key[emb_key] = q_vec

            kb_results = await self.search_service.retrieve_raw(
                session,
                kb=kb,
                query=query,
                limit=limit,
                min_score=min_score,
                filters=filters,
                max_per_document=None if len(kbs) > 1 else max_per_document,
                search_mode=eff_mode,
                rerank=False if len(kbs) > 1 else rerank,
                expand_neighbors=0 if len(kbs) > 1 else expand_neighbors,
                query_embedding=q_vec,
            )
            if kb_results:
                per_kb_lists.append(kb_results)

        if not per_kb_lists:
            await emit_callback(
                self.callback_handler,
                "on_retrieval_end",
                kb_ids=kb_ids,
                query=query,
                result_count=0,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
            return []

        if len(kbs) == 1 or len(per_kb_lists) == 1:
            merged_single = _apply_per_doc_cap(per_kb_lists[0], limit, max_per_document)
            await emit_callback(
                self.callback_handler,
                "on_retrieval_end",
                kb_ids=kb_ids,
                query=query,
                result_count=len(merged_single),
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
            logger.debug(
                "Retrieved %d chunk(s) from kb=%s",
                len(merged_single),
                merged_single[0].get("knowledge_base_id", kbs[0].id),
            )
            return merged_single

        # Fuse heterogeneous KBs by RRF rank so differing embedding scales don't dominate
        fused = reciprocal_rank_fusion(
            per_kb_lists,
            limit=max(limit * 2, limit),
        )
        use_rerank = (
            (self.search_service.reranker is not None)
            if rerank is None
            else bool(rerank)
        )
        if use_rerank and self.search_service.reranker is not None:
            fused = await self.search_service.reranker.rerank(
                query, fused, top_k=max(limit * 2, limit)
            )
        merged = _apply_per_doc_cap(fused, limit, max_per_document)
        if expand_neighbors > 0:
            merged = await self.search_service._expand_neighbor_chunks(
                session, merged, expand_neighbors
            )
        await emit_callback(
            self.callback_handler,
            "on_retrieval_end",
            kb_ids=kb_ids,
            query=query,
            result_count=len(merged),
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
        logger.debug("Retrieved %d RRF-merged chunk(s) across %d KBs", len(merged), len(kbs))
        return merged

    async def _resolve_history_and_persist_user(
        self,
        session: AsyncSession,
        *,
        normalized: List[ChatMessage],
        conversation_id: Optional[str],
        scoped_kb_id: Optional[str],
        agent_id: Optional[str],
        persist_user_message: bool = True,
    ) -> Tuple[str, str, List[Dict[str, str]], bool]:
        user_msgs = [m for m in normalized if m.role == "user" and m.content.strip()]
        if not user_msgs:
            raise ValidationError("At least one non-empty user message is required")
        query = user_msgs[-1].content.strip()

        is_new_conv = False
        if conversation_id:
            conv = await self.conv_repo.get_or_raise(
                session,
                conversation_id,
                knowledge_base_id=scoped_kb_id,
                agent_id=agent_id,
            )
            conv_id = conv.id
        elif persist_user_message:
            conv = await self.conv_repo.create(
                session,
                knowledge_base_id=scoped_kb_id,
                agent_id=agent_id,
                title=query[:80],
            )
            conv_id = conv.id
        else:
            conv_id = str(uuid.uuid4())
            is_new_conv = True

        if len(normalized) > 1:
            last_user_idx = max(
                idx for idx, m in enumerate(normalized) if m.role == "user" and m.content.strip()
            )
            history = [
                {"role": m.role, "content": m.content} for m in normalized[:last_user_idx]
            ]
        elif not is_new_conv and self.config.conversation_history_limit > 0:
            db_messages = await self.conv_repo.get_messages(
                session,
                conv_id,
                limit=self.config.conversation_history_limit,
                latest=True,
            )
            history = [{"role": m.role, "content": m.content} for m in db_messages]
        else:
            history = []

        if persist_user_message:
            await self.conv_repo.add_message(
                session, conversation_id=conv_id, role="user", content=query
            )
        return conv_id, query, history, is_new_conv

    async def _prepare_kb_turn(
        self,
        session: AsyncSession,
        *,
        knowledge_base_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        conversation_id: Optional[str] = None,
        use_knowledge_base: bool = True,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        max_per_document: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        search_mode: Optional[str] = None,
        rerank: Optional[bool] = None,
        expand_neighbors: int = 0,
        rewrite_query: Optional[bool] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        persist_user_message: bool = True,
    ) -> _PreparedTurn:
        kb = await self.kb_repo.get_or_raise(session, knowledge_base_id)
        normalized = _normalize_messages(messages)

        conv_id, query, history, is_new_conv = await self._resolve_history_and_persist_user(
            session,
            normalized=normalized,
            conversation_id=conversation_id,
            scoped_kb_id=kb.id,
            agent_id=None,
            persist_user_message=persist_user_message,
        )

        chosen_provider, chosen_model = self.providers.resolve_llm(
            provider=llm_provider or (None if llm_model else kb.llm_provider),
            model=llm_model
            or (
                None
                if llm_provider and llm_provider != kb.llm_provider
                else kb.llm_model
            ),
        )

        eff_rewrite = (
            self.config.default_rewrite_query
            if rewrite_query is None
            else rewrite_query
        )
        retrieval_query = query
        if use_knowledge_base and eff_rewrite and history:
            retrieval_query = await self._rewrite_query_with_history(
                query=query,
                history=history,
                provider_name=chosen_provider,
                model_name=chosen_model,
            )

        sources: List[SourceCitation] = []
        context_sections: List[str] = []
        retrieval_ms: Optional[float] = None
        if use_knowledge_base:
            t_ret = time.perf_counter()
            chunks = await self._retrieve_across_kbs(
                session,
                kbs=[kb],
                query=retrieval_query,
                limit=limit if limit is not None else self.config.default_retrieval_limit,
                min_score=(
                    min_score
                    if min_score is not None
                    else self.config.default_min_similarity_score
                ),
                max_per_document=(
                    max_per_document
                    if max_per_document is not None
                    else self.config.default_max_per_document
                ),
                filters=filters,
                search_mode=search_mode,
                rerank=rerank,
                expand_neighbors=expand_neighbors,
            )
            retrieval_ms = round((time.perf_counter() - t_ret) * 1000, 2)
            context_sections, sources = self._build_context_and_sources(chunks)

        system_prompt = (
            kb.system_prompt.strip()
            if kb.system_prompt and kb.system_prompt.strip()
            else DEFAULT_SYSTEM_PROMPT
        )
        llm_messages, kept_sections = self._build_llm_messages_with_count(
            system_prompt=system_prompt,
            query=query,
            history=history,
            context_sections=context_sections,
            use_knowledge_base=use_knowledge_base,
        )
        if use_knowledge_base and kept_sections < len(sources):
            sources = sources[:kept_sections]

        return _PreparedTurn(
            knowledge_base_id=kb.id,
            knowledge_base_ids=[kb.id],
            agent_id=None,
            conversation_id=conv_id,
            llm_provider=chosen_provider,
            llm_model=chosen_model,
            llm_messages=llm_messages,
            sources=sources,
            temperature=(
                temperature
                if temperature is not None
                else self.config.default_temperature
            ),
            max_tokens=max_tokens,
            user_query=query,
            is_new_conversation=is_new_conv,
            scoped_kb_id=kb.id,
            retrieval_ms=retrieval_ms,
        )

    async def _prepare_agent_turn(
        self,
        session: AsyncSession,
        *,
        agent_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        conversation_id: Optional[str] = None,
        knowledge_base_id: Optional[str] = None,
        use_knowledge_base: Optional[bool] = None,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        max_per_document: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        search_mode: Optional[str] = None,
        rerank: Optional[bool] = None,
        expand_neighbors: int = 0,
        rewrite_query: Optional[bool] = None,
        agentic: bool = False,
        max_agent_steps: int = 4,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        persist_user_message: bool = True,
    ) -> _PreparedTurn:
        agent = await self.agent_repo.get_or_raise(session, agent_id)
        normalized = _normalize_messages(messages)

        attached_ids = agent.knowledge_base_ids
        if knowledge_base_id is not None:
            if knowledge_base_id not in attached_ids:
                raise ValidationError(
                    f"Knowledge base '{knowledge_base_id}' is not configured for agent '{agent.name}'"
                )
            target_kb_ids = [knowledge_base_id]
        else:
            target_kb_ids = attached_ids

        target_kbs = [
            await self.kb_repo.get_or_raise(session, kb_id) for kb_id in target_kb_ids
        ]
        scoped_kb_id = target_kbs[0].id if len(target_kbs) == 1 else None

        conv_id, query, history, is_new_conv = await self._resolve_history_and_persist_user(
            session,
            normalized=normalized,
            conversation_id=conversation_id,
            scoped_kb_id=scoped_kb_id,
            agent_id=agent.id,
            persist_user_message=persist_user_message,
        )

        # Precedence: per-call override -> agent settings -> single KB settings -> global default
        raw_provider = (
            llm_provider
            or agent.llm_provider
            or (
                None
                if (llm_model or agent.llm_model)
                else (target_kbs[0].llm_provider if len(target_kbs) == 1 else None)
            )
        )
        raw_model = llm_model or (
            None
            if llm_provider and llm_provider != agent.llm_provider
            else agent.llm_model
        )
        if (
            raw_model is None
            and raw_provider is None
            and len(target_kbs) == 1
        ):
            raw_provider = target_kbs[0].llm_provider
            raw_model = target_kbs[0].llm_model

        chosen_provider, chosen_model = self.providers.resolve_llm(
            provider=raw_provider, model=raw_model
        )

        eff_use_kb = (
            agent.use_knowledge_base
            if use_knowledge_base is None
            else use_knowledge_base
        )
        eff_filters: Optional[Dict[str, Any]] = None
        if agent.default_filters or filters:
            eff_filters = {**(agent.default_filters or {}), **(filters or {})}

        eff_rewrite = (
            self.config.default_rewrite_query
            if rewrite_query is None
            else rewrite_query
        )
        retrieval_query = query
        if eff_use_kb and target_kbs and eff_rewrite and history and not agentic:
            retrieval_query = await self._rewrite_query_with_history(
                query=query,
                history=history,
                provider_name=chosen_provider,
                model_name=chosen_model,
            )

        sources: List[SourceCitation] = []
        context_sections: List[str] = []
        retrieval_ms: Optional[float] = None
        agentic_params: Optional[Dict[str, Any]] = None
        eff_temp = temperature if temperature is not None else agent.temperature
        eff_max_tokens = max_tokens if max_tokens is not None else agent.max_tokens

        if agentic and eff_use_kb and target_kbs:
            base_msgs = self._build_llm_messages(
                system_prompt=agent.system_prompt,
                query=query,
                history=history,
                context_sections=[],
                use_knowledge_base=False,
            )
            llm_messages = base_msgs
            agentic_params = {
                "agent": agent,
                "target_kbs": target_kbs,
                "filters": eff_filters,
                "search_mode": search_mode,
                "max_steps": max_agent_steps,
            }
        else:
            if eff_use_kb and target_kbs:
                t_ret = time.perf_counter()
                chunks = await self._retrieve_across_kbs(
                    session,
                    kbs=target_kbs,
                    query=retrieval_query,
                    limit=limit if limit is not None else agent.retrieval_limit,
                    min_score=(
                        min_score if min_score is not None else agent.min_similarity_score
                    ),
                    max_per_document=(
                        max_per_document
                        if max_per_document is not None
                        else agent.max_per_document
                    ),
                    filters=eff_filters,
                    search_mode=search_mode,
                    rerank=rerank,
                    expand_neighbors=expand_neighbors,
                )
                retrieval_ms = round((time.perf_counter() - t_ret) * 1000, 2)
                context_sections, sources = self._build_context_and_sources(chunks)

            llm_messages, kept_sections = self._build_llm_messages_with_count(
                system_prompt=agent.system_prompt,
                query=query,
                history=history,
                context_sections=context_sections,
                use_knowledge_base=eff_use_kb and bool(target_kbs),
            )
            if eff_use_kb and target_kbs and kept_sections < len(sources):
                sources = sources[:kept_sections]

        return _PreparedTurn(
            knowledge_base_id=scoped_kb_id,
            knowledge_base_ids=[kb.id for kb in target_kbs],
            agent_id=agent.id,
            conversation_id=conv_id,
            llm_provider=chosen_provider,
            llm_model=chosen_model,
            llm_messages=llm_messages,
            sources=sources,
            temperature=eff_temp,
            max_tokens=eff_max_tokens,
            user_query=query,
            is_new_conversation=is_new_conv,
            scoped_kb_id=scoped_kb_id,
            retrieval_ms=retrieval_ms,
            agentic_params=agentic_params,
        )

    async def _execute_chat(
        self, session: AsyncSession, prepared: _PreparedTurn
    ) -> ChatResponse:
        provider = self.providers.get(prepared.llm_provider)
        logger.info(
            "Executing chat completion (provider=%s, model=%s, conv=%s, agent=%s, sources=%d)",
            prepared.llm_provider,
            prepared.llm_model,
            prepared.conversation_id,
            prepared.agent_id,
            len(prepared.sources),
        )
        await emit_callback(
            self.callback_handler,
            "on_llm_start",
            provider=prepared.llm_provider,
            model=prepared.llm_model,
            message_count=len(prepared.llm_messages),
        )
        t_llm = time.perf_counter()
        try:
            if prepared.agentic_params is not None:
                ap = prepared.agentic_params
                assistant_text, chunks, usage = await self.agent_runner.run(
                    session,
                    agent=ap["agent"],
                    target_kbs=ap["target_kbs"],
                    provider=provider,
                    model=prepared.llm_model,
                    messages=prepared.llm_messages,
                    filters=ap["filters"],
                    search_mode=ap["search_mode"],
                    temperature=prepared.temperature,
                    max_tokens=prepared.max_tokens,
                    max_steps=ap["max_steps"],
                    max_context_tokens=self.config.max_context_tokens,
                )
                _, prepared.sources = self._build_context_and_sources(chunks)
            else:
                assistant_text, usage = await provider.chat_complete(
                    model=prepared.llm_model,
                    messages=prepared.llm_messages,
                    max_tokens=prepared.max_tokens,
                    temperature=prepared.temperature,
                )
        except Exception as exc:
            await emit_callback(
                self.callback_handler,
                "on_llm_error",
                provider=prepared.llm_provider,
                model=prepared.llm_model,
                error=exc,
            )
            raise

        llm_ms = round((time.perf_counter() - t_llm) * 1000, 2)
        await emit_callback(
            self.callback_handler,
            "on_llm_end",
            provider=prepared.llm_provider,
            model=prepared.llm_model,
            usage=usage,
            latency_ms=llm_ms,
        )
        logger.debug(
            "Completed chat turn (conv=%s, usage=%s)",
            prepared.conversation_id,
            usage,
        )

        latency_ms: Dict[str, float] = {"llm_ms": llm_ms}
        if prepared.retrieval_ms is not None:
            latency_ms["retrieval_ms"] = prepared.retrieval_ms
        latency_ms["total_ms"] = round(
            llm_ms + (latency_ms.get("retrieval_ms") or 0.0), 2
        )

        await self.conv_repo.add_message(
            session,
            conversation_id=prepared.conversation_id,
            role="assistant",
            content=assistant_text,
            metadata={
                "provider": prepared.llm_provider,
                "model": prepared.llm_model,
                "sources": [s.model_dump() for s in prepared.sources],
                "usage": usage,
                "latency_ms": latency_ms,
            },
        )

        return ChatResponse(
            message=ChatMessage(role="assistant", content=assistant_text),
            conversation_id=prepared.conversation_id,
            knowledge_base_id=prepared.knowledge_base_id,
            knowledge_base_ids=prepared.knowledge_base_ids,
            agent_id=prepared.agent_id,
            sources=prepared.sources,
            usage=usage or None,
            latency_ms=latency_ms,
        )

    async def _execute_stream(
        self, prepared: _PreparedTurn
    ) -> AsyncIterator[ChatStreamChunk]:
        provider = self.providers.get(prepared.llm_provider)
        logger.info(
            "Starting streaming chat (provider=%s, model=%s, conv=%s, agent=%s, sources=%d)",
            prepared.llm_provider,
            prepared.llm_model,
            prepared.conversation_id,
            prepared.agent_id,
            len(prepared.sources),
        )
        collected: List[str] = []
        usage: Optional[Dict[str, int]] = None
        await emit_callback(
            self.callback_handler,
            "on_llm_start",
            provider=prepared.llm_provider,
            model=prepared.llm_model,
            message_count=len(prepared.llm_messages),
        )
        t_start = time.perf_counter()
        ttft_ms: Optional[float] = None

        try:
            if prepared.agentic_params is not None:
                ap = prepared.agentic_params
                async with self.database.session() as ag_session:
                    full_text, chunks, usage = await self.agent_runner.run(
                        ag_session,
                        agent=ap["agent"],
                        target_kbs=ap["target_kbs"],
                        provider=provider,
                        model=prepared.llm_model,
                        messages=prepared.llm_messages,
                        filters=ap["filters"],
                        search_mode=ap["search_mode"],
                        temperature=prepared.temperature,
                        max_tokens=prepared.max_tokens,
                        max_steps=ap["max_steps"],
                        max_context_tokens=self.config.max_context_tokens,
                    )
                _, prepared.sources = self._build_context_and_sources(chunks)
                if full_text:
                    ttft_ms = round((time.perf_counter() - t_start) * 1000, 2)
                    yield ChatStreamChunk(
                        delta=full_text,
                        conversation_id=prepared.conversation_id,
                        knowledge_base_id=prepared.knowledge_base_id,
                        knowledge_base_ids=prepared.knowledge_base_ids,
                        agent_id=prepared.agent_id,
                        done=False,
                    )
            else:
                async for delta, chunk_usage in provider.chat_stream(
                    model=prepared.llm_model,
                    messages=prepared.llm_messages,
                    temperature=prepared.temperature,
                    max_tokens=prepared.max_tokens,
                ):
                    if chunk_usage is not None:
                        usage = chunk_usage
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t_start) * 1000, 2)
                        collected.append(delta)
                        yield ChatStreamChunk(
                            delta=delta,
                            conversation_id=prepared.conversation_id,
                            knowledge_base_id=prepared.knowledge_base_id,
                            knowledge_base_ids=prepared.knowledge_base_ids,
                            agent_id=prepared.agent_id,
                            done=False,
                        )
                full_text = "".join(collected)
        except Exception as exc:
            await emit_callback(
                self.callback_handler,
                "on_llm_error",
                provider=prepared.llm_provider,
                model=prepared.llm_model,
                error=exc,
            )
            raise

        llm_ms = round((time.perf_counter() - t_start) * 1000, 2)
        await emit_callback(
            self.callback_handler,
            "on_llm_end",
            provider=prepared.llm_provider,
            model=prepared.llm_model,
            usage=usage,
            latency_ms=llm_ms,
        )
        latency_ms: Dict[str, float] = {"llm_ms": llm_ms}
        if ttft_ms is not None:
            latency_ms["ttft_ms"] = ttft_ms
        if prepared.retrieval_ms is not None:
            latency_ms["retrieval_ms"] = prepared.retrieval_ms
        latency_ms["total_ms"] = round(
            llm_ms + (latency_ms.get("retrieval_ms") or 0.0), 2
        )

        logger.debug(
            "Completed streaming chat turn (conv=%s, chars=%d, usage=%s)",
            prepared.conversation_id,
            len(full_text),
            usage,
        )
        async with self.database.session() as session:
            if prepared.is_new_conversation:
                await self.conv_repo.create(
                    session,
                    conversation_id=prepared.conversation_id,
                    knowledge_base_id=prepared.scoped_kb_id,
                    agent_id=prepared.agent_id,
                    title=prepared.user_query[:80],
                )
                prepared.is_new_conversation = False
            else:
                existing_conv = await self.conv_repo.get(session, prepared.conversation_id)
                if existing_conv is None:
                    raise NotFoundError(
                        f"Conversation '{prepared.conversation_id}' was deleted during streaming"
                    )
            if prepared.user_query:
                await self.conv_repo.add_message(
                    session,
                    conversation_id=prepared.conversation_id,
                    role="user",
                    content=prepared.user_query,
                )
                prepared.user_query = ""
            await self.conv_repo.add_message(
                session,
                conversation_id=prepared.conversation_id,
                role="assistant",
                content=full_text,
                metadata={
                    "provider": prepared.llm_provider,
                    "model": prepared.llm_model,
                    "sources": [s.model_dump() for s in prepared.sources],
                    "usage": usage or {},
                    "latency_ms": latency_ms,
                },
            )

        yield ChatStreamChunk(
            delta="",
            conversation_id=prepared.conversation_id,
            knowledge_base_id=prepared.knowledge_base_id,
            knowledge_base_ids=prepared.knowledge_base_ids,
            agent_id=prepared.agent_id,
            done=True,
            sources=prepared.sources,
            usage=usage,
            latency_ms=latency_ms,
        )

    async def chat(
        self,
        session: AsyncSession,
        *,
        knowledge_base_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        agent_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        use_knowledge_base: Optional[bool] = None,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        max_per_document: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        search_mode: Optional[str] = None,
        rerank: Optional[bool] = None,
        expand_neighbors: int = 0,
        rewrite_query: Optional[bool] = None,
        agentic: bool = False,
        max_agent_steps: int = 4,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ChatResponse:
        """Execute a single KB-scoped chat turn (optionally via an assigned Agent)."""
        if agent_id is not None:
            return await self.chat_with_agent(
                session,
                agent_id=agent_id,
                messages=messages,
                conversation_id=conversation_id,
                knowledge_base_id=knowledge_base_id,
                use_knowledge_base=use_knowledge_base,
                limit=limit,
                min_score=min_score,
                max_per_document=max_per_document,
                filters=filters,
                search_mode=search_mode,
                rerank=rerank,
                expand_neighbors=expand_neighbors,
                rewrite_query=rewrite_query,
                agentic=agentic,
                max_agent_steps=max_agent_steps,
                llm_provider=llm_provider,
                llm_model=llm_model,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        prepared = await self._prepare_kb_turn(
            session,
            knowledge_base_id=knowledge_base_id,
            messages=messages,
            conversation_id=conversation_id,
            use_knowledge_base=True if use_knowledge_base is None else use_knowledge_base,
            limit=limit,
            min_score=min_score,
            max_per_document=max_per_document,
            filters=filters,
            search_mode=search_mode,
            rerank=rerank,
            expand_neighbors=expand_neighbors,
            rewrite_query=rewrite_query,
            llm_provider=llm_provider,
            llm_model=llm_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return await self._execute_chat(session, prepared)

    async def prepare_chat_stream(
        self,
        *,
        knowledge_base_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        agent_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        use_knowledge_base: Optional[bool] = None,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        max_per_document: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        search_mode: Optional[str] = None,
        rerank: Optional[bool] = None,
        expand_neighbors: int = 0,
        rewrite_query: Optional[bool] = None,
        agentic: bool = False,
        max_agent_steps: int = 4,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> _PreparedTurn:
        """Validate, retrieve context, and prepare a KB-scoped stream without premature writes."""
        if agent_id is not None:
            return await self.prepare_agent_stream(
                agent_id=agent_id,
                messages=messages,
                conversation_id=conversation_id,
                knowledge_base_id=knowledge_base_id,
                use_knowledge_base=use_knowledge_base,
                limit=limit,
                min_score=min_score,
                max_per_document=max_per_document,
                filters=filters,
                search_mode=search_mode,
                rerank=rerank,
                expand_neighbors=expand_neighbors,
                rewrite_query=rewrite_query,
                agentic=agentic,
                max_agent_steps=max_agent_steps,
                llm_provider=llm_provider,
                llm_model=llm_model,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        async with self.database.session() as session:
            return await self._prepare_kb_turn(
                session,
                knowledge_base_id=knowledge_base_id,
                messages=messages,
                conversation_id=conversation_id,
                use_knowledge_base=(
                    True if use_knowledge_base is None else use_knowledge_base
                ),
                limit=limit,
                min_score=min_score,
                max_per_document=max_per_document,
                filters=filters,
                search_mode=search_mode,
                rerank=rerank,
                expand_neighbors=expand_neighbors,
                rewrite_query=rewrite_query,
                llm_provider=llm_provider,
                llm_model=llm_model,
                max_tokens=max_tokens,
                temperature=temperature,
                persist_user_message=False,
            )

    async def prepare_agent_stream(
        self,
        *,
        agent_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        conversation_id: Optional[str] = None,
        knowledge_base_id: Optional[str] = None,
        use_knowledge_base: Optional[bool] = None,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        max_per_document: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        search_mode: Optional[str] = None,
        rerank: Optional[bool] = None,
        expand_neighbors: int = 0,
        rewrite_query: Optional[bool] = None,
        agentic: bool = False,
        max_agent_steps: int = 4,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> _PreparedTurn:
        """Validate, retrieve context, and prepare an Agent stream without premature writes."""
        async with self.database.session() as session:
            return await self._prepare_agent_turn(
                session,
                agent_id=agent_id,
                messages=messages,
                conversation_id=conversation_id,
                knowledge_base_id=knowledge_base_id,
                use_knowledge_base=use_knowledge_base,
                limit=limit,
                min_score=min_score,
                max_per_document=max_per_document,
                filters=filters,
                search_mode=search_mode,
                rerank=rerank,
                expand_neighbors=expand_neighbors,
                rewrite_query=rewrite_query,
                agentic=agentic,
                max_agent_steps=max_agent_steps,
                llm_provider=llm_provider,
                llm_model=llm_model,
                max_tokens=max_tokens,
                temperature=temperature,
                persist_user_message=False,
            )

    async def execute_prepared_stream(
        self, prepared: _PreparedTurn
    ) -> AsyncIterator[ChatStreamChunk]:
        """Stream an already-prepared turn and persist messages atomically upon completion."""
        async for chunk in self._execute_stream(prepared):
            yield chunk

    async def chat_stream(
        self,
        *,
        knowledge_base_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        agent_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        use_knowledge_base: Optional[bool] = None,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        max_per_document: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        search_mode: Optional[str] = None,
        rerank: Optional[bool] = None,
        expand_neighbors: int = 0,
        rewrite_query: Optional[bool] = None,
        agentic: bool = False,
        max_agent_steps: int = 4,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[ChatStreamChunk]:
        """Stream KB-scoped chat tokens (optionally via an assigned Agent)."""
        prepared = await self.prepare_chat_stream(
            knowledge_base_id=knowledge_base_id,
            messages=messages,
            agent_id=agent_id,
            conversation_id=conversation_id,
            use_knowledge_base=use_knowledge_base,
            limit=limit,
            min_score=min_score,
            max_per_document=max_per_document,
            filters=filters,
            search_mode=search_mode,
            rerank=rerank,
            expand_neighbors=expand_neighbors,
            rewrite_query=rewrite_query,
            agentic=agentic,
            max_agent_steps=max_agent_steps,
            llm_provider=llm_provider,
            llm_model=llm_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        async for chunk in self._execute_stream(prepared):
            yield chunk

    async def chat_with_agent(
        self,
        session: AsyncSession,
        *,
        agent_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        conversation_id: Optional[str] = None,
        knowledge_base_id: Optional[str] = None,
        use_knowledge_base: Optional[bool] = None,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        max_per_document: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        search_mode: Optional[str] = None,
        rerank: Optional[bool] = None,
        expand_neighbors: int = 0,
        rewrite_query: Optional[bool] = None,
        agentic: bool = False,
        max_agent_steps: int = 4,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ChatResponse:
        """Chat with a configured Agent within its assigned Knowledge Base(s)."""
        prepared = await self._prepare_agent_turn(
            session,
            agent_id=agent_id,
            messages=messages,
            conversation_id=conversation_id,
            knowledge_base_id=knowledge_base_id,
            use_knowledge_base=use_knowledge_base,
            limit=limit,
            min_score=min_score,
            max_per_document=max_per_document,
            filters=filters,
            search_mode=search_mode,
            rerank=rerank,
            expand_neighbors=expand_neighbors,
            rewrite_query=rewrite_query,
            agentic=agentic,
            max_agent_steps=max_agent_steps,
            llm_provider=llm_provider,
            llm_model=llm_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return await self._execute_chat(session, prepared)

    async def chat_with_agent_stream(
        self,
        *,
        agent_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        conversation_id: Optional[str] = None,
        knowledge_base_id: Optional[str] = None,
        use_knowledge_base: Optional[bool] = None,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        max_per_document: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        search_mode: Optional[str] = None,
        rerank: Optional[bool] = None,
        expand_neighbors: int = 0,
        rewrite_query: Optional[bool] = None,
        agentic: bool = False,
        max_agent_steps: int = 4,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[ChatStreamChunk]:
        """Stream chat tokens for a configured Agent."""
        prepared = await self.prepare_agent_stream(
            agent_id=agent_id,
            messages=messages,
            conversation_id=conversation_id,
            knowledge_base_id=knowledge_base_id,
            use_knowledge_base=use_knowledge_base,
            limit=limit,
            min_score=min_score,
            max_per_document=max_per_document,
            filters=filters,
            search_mode=search_mode,
            rerank=rerank,
            expand_neighbors=expand_neighbors,
            rewrite_query=rewrite_query,
            agentic=agentic,
            max_agent_steps=max_agent_steps,
            llm_provider=llm_provider,
            llm_model=llm_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        async for chunk in self._execute_stream(prepared):
            yield chunk
