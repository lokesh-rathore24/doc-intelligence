"""KB-scoped and Agent-scoped Retrieval-Augmented Generation and streaming chat service."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.config import DocIntelligenceConfig
from doc_intelligence.db.database import Database
from doc_intelligence.db.models import KnowledgeBase
from doc_intelligence.db.vector_store import BaseVectorStore
from doc_intelligence.exceptions import ValidationError
from doc_intelligence.ingestion.embeddings import EmbeddingService
from doc_intelligence.prompts import (
    DEFAULT_SYSTEM_PROMPT,
    USER_MESSAGE_NO_CONTEXT,
    USER_MESSAGE_WITH_CONTEXT,
)
from doc_intelligence.providers.registry import ProviderRegistry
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
    ) -> None:
        self.config = config
        self.database = database
        self.kb_repo = kb_repo
        self.agent_repo = agent_repo
        self.conv_repo = conv_repo
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.providers = provider_registry

    def _build_context_and_sources(
        self, context_chunks: List[Dict[str, Any]]
    ) -> Tuple[List[str], List[SourceCitation]]:
        sections: List[str] = []
        sources: List[SourceCitation] = []
        preview_len = self.config.text_preview_length

        for idx, chunk in enumerate(context_chunks, 1):
            doc_name = chunk.get("document_filename") or "Unknown"
            chunk_idx = chunk.get("chunk_index", 0)
            chunk_text = chunk["text"].strip()

            sections.append(
                f"--- Context {idx} (Source: {doc_name}, Section {chunk_idx}) ---\n{chunk_text}"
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
                    similarity_score=chunk.get("similarity_score"),
                    text_preview=preview,
                )
            )
        return sections, sources

    def _build_llm_messages(
        self,
        *,
        system_prompt: str,
        query: str,
        history: List[Dict[str, str]],
        context_sections: List[str],
        use_knowledge_base: bool,
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

        limit = self.config.conversation_history_limit
        recent = history[-limit:] if limit > 0 and len(history) > limit else (
            [] if limit == 0 else history
        )
        for msg in recent:
            if msg.get("role") and msg.get("content") is not None:
                messages.append({"role": msg["role"], "content": msg["content"]})

        if use_knowledge_base:
            if context_sections:
                user_content = USER_MESSAGE_WITH_CONTEXT.format(
                    context_text="\n\n".join(context_sections),
                    query=query,
                )
            else:
                user_content = USER_MESSAGE_NO_CONTEXT.format(query=query)
        else:
            user_content = query

        messages.append({"role": "user", "content": user_content})
        return messages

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
    ) -> List[Dict[str, Any]]:
        """Retrieve and merge top chunks across one or more Knowledge Bases."""
        if not kbs:
            return []

        query_vecs_by_key: Dict[Tuple[str, str], np.ndarray] = {}
        all_results: List[Dict[str, Any]] = []

        for kb in kbs:
            emb_key = (kb.embedding_provider, kb.embedding_model)
            q_vec = query_vecs_by_key.get(emb_key)
            if q_vec is None:
                raw_vec = await self.embedding_service.generate_embedding(
                    query, model=kb.embedding_model, provider=kb.embedding_provider
                )
                q_vec = np.asarray(raw_vec, dtype=np.float32)
                query_vecs_by_key[emb_key] = q_vec

            kb_results = await self.vector_store.search(
                session=session,
                knowledge_base_id=kb.id,
                query_embedding=q_vec,
                limit=limit,
                min_score=min_score,
                filters=filters,
                max_per_document=max_per_document,
            )
            all_results.extend(kb_results)

        if len(kbs) > 1:
            all_results.sort(
                key=lambda item: float(item.get("similarity_score") or 0.0),
                reverse=True,
            )
            merged = all_results[:limit]
            logger.debug(
                "Retrieved %d merged chunk(s) across %d KBs",
                len(merged),
                len(kbs),
            )
            return merged
        logger.debug(
            "Retrieved %d chunk(s) from kb=%s",
            len(all_results),
            kbs[0].id,
        )
        return all_results

    async def _resolve_history_and_persist_user(
        self,
        session: AsyncSession,
        *,
        normalized: List[ChatMessage],
        conversation_id: Optional[str],
        scoped_kb_id: Optional[str],
        agent_id: Optional[str],
    ) -> Tuple[str, str, List[Dict[str, str]]]:
        user_msgs = [m for m in normalized if m.role == "user" and m.content.strip()]
        if not user_msgs:
            raise ValidationError("At least one non-empty user message is required")
        query = user_msgs[-1].content.strip()

        if conversation_id:
            conv = await self.conv_repo.get_or_raise(
                session,
                conversation_id,
                knowledge_base_id=scoped_kb_id,
                agent_id=agent_id,
            )
        else:
            conv = await self.conv_repo.create(
                session,
                knowledge_base_id=scoped_kb_id,
                agent_id=agent_id,
                title=query[:80],
            )

        if len(normalized) > 1:
            history = [
                {"role": m.role, "content": m.content} for m in normalized[:-1]
            ]
        else:
            db_messages = await self.conv_repo.get_messages(
                session,
                conv.id,
                limit=self.config.conversation_history_limit or None,
            )
            history = [{"role": m.role, "content": m.content} for m in db_messages]

        await self.conv_repo.add_message(
            session, conversation_id=conv.id, role="user", content=query
        )
        return conv.id, query, history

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
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> _PreparedTurn:
        kb = await self.kb_repo.get_or_raise(session, knowledge_base_id)
        normalized = _normalize_messages(messages)

        conv_id, query, history = await self._resolve_history_and_persist_user(
            session,
            normalized=normalized,
            conversation_id=conversation_id,
            scoped_kb_id=kb.id,
            agent_id=None,
        )

        sources: List[SourceCitation] = []
        context_sections: List[str] = []
        if use_knowledge_base:
            chunks = await self._retrieve_across_kbs(
                session,
                kbs=[kb],
                query=query,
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
            )
            context_sections, sources = self._build_context_and_sources(chunks)

        chosen_provider, chosen_model = self.providers.resolve_llm(
            provider=llm_provider or kb.llm_provider,
            model=llm_model or (None if llm_provider and llm_provider != kb.llm_provider else kb.llm_model),
        )

        system_prompt = (
            kb.system_prompt.strip()
            if kb.system_prompt and kb.system_prompt.strip()
            else DEFAULT_SYSTEM_PROMPT
        )
        llm_messages = self._build_llm_messages(
            system_prompt=system_prompt,
            query=query,
            history=history,
            context_sections=context_sections,
            use_knowledge_base=use_knowledge_base,
        )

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
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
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

        conv_id, query, history = await self._resolve_history_and_persist_user(
            session,
            normalized=normalized,
            conversation_id=conversation_id,
            scoped_kb_id=scoped_kb_id,
            agent_id=agent.id,
        )

        eff_use_kb = (
            agent.use_knowledge_base
            if use_knowledge_base is None
            else use_knowledge_base
        )
        eff_filters: Optional[Dict[str, Any]] = None
        if agent.default_filters or filters:
            eff_filters = {**(agent.default_filters or {}), **(filters or {})}

        sources: List[SourceCitation] = []
        context_sections: List[str] = []
        if eff_use_kb and target_kbs:
            chunks = await self._retrieve_across_kbs(
                session,
                kbs=target_kbs,
                query=query,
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
            )
            context_sections, sources = self._build_context_and_sources(chunks)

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

        llm_messages = self._build_llm_messages(
            system_prompt=agent.system_prompt,
            query=query,
            history=history,
            context_sections=context_sections,
            use_knowledge_base=eff_use_kb and bool(target_kbs),
        )

        return _PreparedTurn(
            knowledge_base_id=scoped_kb_id,
            knowledge_base_ids=[kb.id for kb in target_kbs],
            agent_id=agent.id,
            conversation_id=conv_id,
            llm_provider=chosen_provider,
            llm_model=chosen_model,
            llm_messages=llm_messages,
            sources=sources,
            temperature=(
                temperature if temperature is not None else agent.temperature
            ),
            max_tokens=max_tokens if max_tokens is not None else agent.max_tokens,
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
        assistant_text, usage = await provider.chat_complete(
            model=prepared.llm_model,
            messages=prepared.llm_messages,
            max_tokens=prepared.max_tokens,
            temperature=prepared.temperature,
        )
        logger.debug(
            "Completed chat turn (conv=%s, usage=%s)",
            prepared.conversation_id,
            usage,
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

        async for delta, chunk_usage in provider.chat_stream(
            model=prepared.llm_model,
            messages=prepared.llm_messages,
            temperature=prepared.temperature,
            max_tokens=prepared.max_tokens,
        ):
            if chunk_usage is not None:
                usage = chunk_usage
            if delta:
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
        logger.debug(
            "Completed streaming chat turn (conv=%s, chars=%d, usage=%s)",
            prepared.conversation_id,
            len(full_text),
            usage,
        )
        async with self.database.session() as session:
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
            llm_provider=llm_provider,
            llm_model=llm_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return await self._execute_chat(session, prepared)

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
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[ChatStreamChunk]:
        """Stream KB-scoped chat tokens (optionally via an assigned Agent)."""
        if agent_id is not None:
            async for chunk in self.chat_with_agent_stream(
                agent_id=agent_id,
                messages=messages,
                conversation_id=conversation_id,
                knowledge_base_id=knowledge_base_id,
                use_knowledge_base=use_knowledge_base,
                limit=limit,
                min_score=min_score,
                max_per_document=max_per_document,
                filters=filters,
                llm_provider=llm_provider,
                llm_model=llm_model,
                max_tokens=max_tokens,
                temperature=temperature,
            ):
                yield chunk
            return

        async with self.database.session() as session:
            prepared = await self._prepare_kb_turn(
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
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[ChatStreamChunk]:
        """Stream chat tokens for a configured Agent."""
        async with self.database.session() as session:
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
                llm_provider=llm_provider,
                llm_model=llm_model,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        async for chunk in self._execute_stream(prepared):
            yield chunk
