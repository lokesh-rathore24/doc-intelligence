"""KB-scoped Retrieval-Augmented Generation and streaming chat service."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from openai import APIError, AsyncOpenAI, RateLimitError
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.config import DocIntelligenceConfig
from doc_intelligence.db.database import Database
from doc_intelligence.db.vector_store import BaseVectorStore
from doc_intelligence.exceptions import ConfigurationError, ValidationError
from doc_intelligence.ingestion.embeddings import EmbeddingService
from doc_intelligence.prompts import (
    DEFAULT_SYSTEM_PROMPT,
    USER_MESSAGE_NO_CONTEXT,
    USER_MESSAGE_WITH_CONTEXT,
)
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


class RAGService:
    """Orchestrates KB-scoped retrieval, conversation history, and OpenAI completions."""

    def __init__(
        self,
        *,
        config: DocIntelligenceConfig,
        database: Database,
        kb_repo: KnowledgeBaseRepository,
        conv_repo: ConversationRepository,
        embedding_service: EmbeddingService,
        vector_store: BaseVectorStore,
        openai_client: Optional[AsyncOpenAI] = None,
    ) -> None:
        self.config = config
        self.database = database
        self.kb_repo = kb_repo
        self.conv_repo = conv_repo
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self._client = openai_client

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            api_key = self.config.resolve_api_key()
            if not api_key:
                raise ConfigurationError("OPENAI_API_KEY is required for chat")
            kwargs: Dict[str, Any] = {"api_key": api_key}
            if self.config.openai_base_url:
                kwargs["base_url"] = self.config.openai_base_url
            self._client = AsyncOpenAI(**kwargs)
        return self._client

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

    async def _prepare_chat_turn(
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
    ) -> Tuple[str, str, str, List[Dict[str, str]], List[SourceCitation]]:
        """
        Validate KB/conversation, fetch history + context, persist user message,
        and return (kb_id, conversation_id, llm_model, llm_messages, sources).
        """
        kb = await self.kb_repo.get_or_raise(session, knowledge_base_id)

        normalized = _normalize_messages(messages)
        user_msgs = [m for m in normalized if m.role == "user" and m.content.strip()]
        if not user_msgs:
            raise ValidationError("At least one non-empty user message is required")
        query = user_msgs[-1].content.strip()

        if conversation_id:
            conv = await self.conv_repo.get_or_raise(
                session, conversation_id, knowledge_base_id=kb.id
            )
        else:
            conv = await self.conv_repo.create(
                session, knowledge_base_id=kb.id, title=query[:80]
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

        sources: List[SourceCitation] = []
        context_sections: List[str] = []
        if use_knowledge_base:
            query_vec = await self.embedding_service.generate_embedding(
                query, model=kb.embedding_model
            )
            chunks = await self.vector_store.search(
                session=session,
                knowledge_base_id=kb.id,
                query_embedding=np.asarray(query_vec, dtype=np.float32),
                limit=limit if limit is not None else self.config.default_retrieval_limit,
                min_score=(
                    min_score
                    if min_score is not None
                    else self.config.default_min_similarity_score
                ),
                filters=filters,
                max_per_document=(
                    max_per_document
                    if max_per_document is not None
                    else self.config.default_max_per_document
                ),
            )
            context_sections, sources = self._build_context_and_sources(chunks)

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

        return kb.id, conv.id, kb.llm_model, llm_messages, sources

    async def _complete_with_retry(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int],
        temperature: float,
    ) -> Tuple[str, Dict[str, int]]:
        client = self._get_client()
        max_retries = self.config.default_max_retries

        for attempt in range(max_retries):
            try:
                kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                }
                if max_tokens is not None:
                    kwargs["max_tokens"] = max_tokens

                response = await client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content or ""
                usage: Dict[str, int] = {}
                if response.usage is not None:
                    usage = {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens,
                    }
                return content, usage
            except RateLimitError:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2**attempt)
                else:
                    raise
            except APIError as exc:
                logger.error("OpenAI chat API error: %s", exc)
                raise

        raise RuntimeError("Unreachable retry loop end")

    async def chat(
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
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> ChatResponse:
        """Execute a single KB-scoped chat turn and persist both messages."""
        kb_id, conv_id, llm_model, llm_messages, sources = await self._prepare_chat_turn(
            session,
            knowledge_base_id=knowledge_base_id,
            messages=messages,
            conversation_id=conversation_id,
            use_knowledge_base=use_knowledge_base,
            limit=limit,
            min_score=min_score,
            max_per_document=max_per_document,
            filters=filters,
        )

        effective_temp = (
            temperature if temperature is not None else self.config.default_temperature
        )
        assistant_text, usage = await self._complete_with_retry(
            model=llm_model,
            messages=llm_messages,
            max_tokens=max_tokens,
            temperature=effective_temp,
        )

        await self.conv_repo.add_message(
            session,
            conversation_id=conv_id,
            role="assistant",
            content=assistant_text,
            metadata={
                "sources": [s.model_dump() for s in sources],
                "usage": usage,
            },
        )

        return ChatResponse(
            message=ChatMessage(role="assistant", content=assistant_text),
            conversation_id=conv_id,
            knowledge_base_id=kb_id,
            sources=sources,
            usage=usage or None,
        )

    async def chat_stream(
        self,
        *,
        knowledge_base_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        conversation_id: Optional[str] = None,
        use_knowledge_base: bool = True,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        max_per_document: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[ChatStreamChunk]:
        """Stream assistant response tokens using short non-blocking DB transactions."""
        async with self.database.session() as session:
            kb_id, conv_id, llm_model, llm_messages, sources = (
                await self._prepare_chat_turn(
                    session,
                    knowledge_base_id=knowledge_base_id,
                    messages=messages,
                    conversation_id=conversation_id,
                    use_knowledge_base=use_knowledge_base,
                    limit=limit,
                    min_score=min_score,
                    max_per_document=max_per_document,
                    filters=filters,
                )
            )

        client = self._get_client()
        effective_temp = (
            temperature if temperature is not None else self.config.default_temperature
        )
        kwargs: Dict[str, Any] = {
            "model": llm_model,
            "messages": llm_messages,
            "temperature": effective_temp,
            "stream": True,
        }
        if not self.config.openai_base_url:
            kwargs["stream_options"] = {"include_usage": True}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        collected: List[str] = []
        usage: Optional[Dict[str, int]] = None

        stream = await client.chat.completions.create(**kwargs)
        async for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage = {
                    "prompt_tokens": chunk.usage.prompt_tokens,
                    "completion_tokens": chunk.usage.completion_tokens,
                    "total_tokens": chunk.usage.total_tokens,
                }
            if chunk.choices:
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    collected.append(delta)
                    yield ChatStreamChunk(
                        delta=delta,
                        conversation_id=conv_id,
                        knowledge_base_id=kb_id,
                        done=False,
                    )

        full_text = "".join(collected)
        async with self.database.session() as session:
            await self.conv_repo.add_message(
                session,
                conversation_id=conv_id,
                role="assistant",
                content=full_text,
                metadata={
                    "sources": [s.model_dump() for s in sources],
                    "usage": usage or {},
                },
            )

        yield ChatStreamChunk(
            delta="",
            conversation_id=conv_id,
            knowledge_base_id=kb_id,
            done=True,
            sources=sources,
            usage=usage,
        )
