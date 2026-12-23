"""Public Async and Sync Python SDK clients for the Document Intelligence library."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
from pathlib import Path
from typing import Any, AsyncIterator, BinaryIO, Dict, Iterable, Iterator, List, Optional, Sequence, Union

import httpx
from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from doc_intelligence.config import DocIntelligenceConfig
from doc_intelligence.db.database import Database
from doc_intelligence.db.models import Agent, Document, KnowledgeBase
from doc_intelligence.db.vector_store import BaseVectorStore, VectorStore
from doc_intelligence.exceptions import ValidationError
from doc_intelligence.ingestion.embeddings import EmbeddingService
from doc_intelligence.ingestion.extractors import DocumentExtractor
from doc_intelligence.ingestion.file_storage import LocalFileStorage
from doc_intelligence.ingestion.pipeline import IngestionPipeline
from doc_intelligence.logging import redact_database_url
from doc_intelligence.providers import (
    GeminiProvider,
    OpenAIProvider,
    ProviderRegistry,
    infer_provider_from_model,
)
from doc_intelligence.rag.chat import RAGService
from doc_intelligence.rag.search import SearchService
from doc_intelligence.repositories.agent_repo import AgentRepository
from doc_intelligence.repositories.conversation_repo import ConversationRepository
from doc_intelligence.repositories.document_repo import DocumentRepository
from doc_intelligence.repositories.knowledge_base_repo import KnowledgeBaseRepository
from doc_intelligence.schemas import (
    AgentInfo,
    ChatMessage,
    ChatResponse,
    ChatStreamChunk,
    ConversationDetail,
    ConversationSummary,
    DocumentInfo,
    KnowledgeBaseInfo,
    MessageInfo,
    SearchResponse,
)

logger = logging.getLogger(__name__)


def _agent_to_schema(agent: Agent) -> AgentInfo:
    return AgentInfo(
        id=agent.id,
        name=agent.name,
        description=agent.description,
        system_prompt=agent.system_prompt,
        knowledge_base_ids=agent.knowledge_base_ids,
        llm_provider=agent.llm_provider,
        llm_model=agent.llm_model,
        temperature=agent.temperature,
        max_tokens=agent.max_tokens,
        use_knowledge_base=agent.use_knowledge_base,
        retrieval_limit=agent.retrieval_limit,
        min_similarity_score=agent.min_similarity_score,
        max_per_document=agent.max_per_document,
        default_filters=agent.default_filters or {},
        metadata=agent.meta_data or {},
        created_at=agent.created_at,
        updated_at=agent.updated_at,
    )


def _kb_to_schema(kb: KnowledgeBase, doc_count: int = 0) -> KnowledgeBaseInfo:
    return KnowledgeBaseInfo(
        id=kb.id,
        name=kb.name,
        description=kb.description,
        system_prompt=kb.system_prompt,
        embedding_provider=kb.embedding_provider,
        embedding_model=kb.embedding_model,
        llm_provider=kb.llm_provider,
        llm_model=kb.llm_model,
        chunk_size=kb.chunk_size,
        chunk_overlap=kb.chunk_overlap,
        min_chunk_size=kb.min_chunk_size,
        chunking_strategy=kb.chunking_strategy,
        metadata=kb.meta_data or {},
        document_count=doc_count,
        created_at=kb.created_at,
        updated_at=kb.updated_at,
    )


def _doc_to_schema(
    doc: Document, chunk_count: int = 0, deduplicated: bool = False
) -> DocumentInfo:
    return DocumentInfo(
        id=doc.id,
        knowledge_base_id=doc.knowledge_base_id,
        filename=doc.filename,
        file_path=doc.file_path,
        content_type=doc.content_type,
        file_size=doc.file_size,
        content_hash=doc.content_hash,
        status=doc.status,
        error_message=doc.error_message,
        uploaded_at=doc.uploaded_at,
        chunk_count=chunk_count,
        metadata=doc.meta_data or {},
        deduplicated=deduplicated,
    )


class AsyncDocIntelligence:
    """Async Document Intelligence library client."""

    def __init__(
        self,
        config: Optional[DocIntelligenceConfig] = None,
        *,
        openai_client: Optional[AsyncOpenAI] = None,
        gemini_http_client: Optional[httpx.AsyncClient] = None,
        provider_registry: Optional[ProviderRegistry] = None,
        database: Optional[Database] = None,
        engine: Optional[AsyncEngine] = None,
        session_factory: Optional[async_sessionmaker] = None,
        vector_store: Optional[BaseVectorStore] = None,
        **config_overrides,
    ) -> None:
        if config is None:
            self.config = DocIntelligenceConfig.from_env(**config_overrides)
        elif config_overrides:
            self.config = config.model_copy(update=config_overrides)
        else:
            self.config = config

        self._openai_client = openai_client
        self.database = database or Database(
            database_url=self.config.database_url,
            echo=self.config.sql_echo,
            engine=engine,
            session_factory=session_factory,
            engine_options=self.config.database_engine_options,
            schema=self.config.database_schema,
            auto_create_tables=self.config.auto_create_tables,
        )
        self.kb_repo = KnowledgeBaseRepository()
        self.agent_repo = AgentRepository()
        self.doc_repo = DocumentRepository()
        self.conv_repo = ConversationRepository()
        self.vector_store: BaseVectorStore = vector_store or VectorStore(
            max_cached_kbs=self.config.vector_cache_max_kbs
        )
        self.extractor = DocumentExtractor()
        self.file_storage = LocalFileStorage(self.config.storage_dir)

        if provider_registry is not None:
            self.providers = provider_registry
        else:
            self.providers = ProviderRegistry(
                default_llm_provider=self.config.default_llm_provider,
                default_embedding_provider=self.config.default_embedding_provider,
                default_llm_model=self.config.default_llm_model,
                default_embedding_model=self.config.default_embedding_model,
            )
            self.providers.register(
                "openai",
                OpenAIProvider(
                    api_key=self.config.openai_api_key,
                    api_key_resolver=self.config.resolve_api_key,
                    base_url=self.config.openai_base_url,
                    client=openai_client,
                    max_retries=self.config.default_max_retries,
                ),
            )
            self.providers.register(
                "gemini",
                GeminiProvider(
                    api_key=self.config.gemini_api_key,
                    api_key_resolver=self.config.resolve_gemini_api_key,
                    base_url=self.config.gemini_base_url,
                    http_client=gemini_http_client,
                    max_retries=self.config.default_max_retries,
                ),
            )

        self.embedding_service = EmbeddingService(
            provider=self.config.default_embedding_provider,
            model=self.config.default_embedding_model,
            provider_registry=self.providers,
            batch_size=self.config.embedding_batch_size,
        )
        self.ingestion_pipeline = IngestionPipeline(
            config=self.config,
            kb_repo=self.kb_repo,
            doc_repo=self.doc_repo,
            vector_store=self.vector_store,
            extractor=self.extractor,
            embedding_service=self.embedding_service,
            file_storage=self.file_storage,
            provider_registry=self.providers,
            openai_client=openai_client,
        )
        self.search_service = SearchService(
            config=self.config,
            kb_repo=self.kb_repo,
            embedding_service=self.embedding_service,
            vector_store=self.vector_store,
        )
        self.rag_service = RAGService(
            config=self.config,
            database=self.database,
            kb_repo=self.kb_repo,
            agent_repo=self.agent_repo,
            conv_repo=self.conv_repo,
            embedding_service=self.embedding_service,
            vector_store=self.vector_store,
            provider_registry=self.providers,
        )
        self._initialized = False

    async def initialize(self) -> "AsyncDocIntelligence":
        """Initialize database tables."""
        if not self._initialized:
            await self.database.init_db()
            self._initialized = True
            logger.info(
                "AsyncDocIntelligence initialized (db=%s)",
                redact_database_url(self.config.database_url),
            )
        return self

    async def close(self) -> None:
        """Close database engine, model providers, and clear cached vectors."""
        self.vector_store.clear_cache()
        await self.providers.close()
        await self.database.close()
        self._initialized = False
        logger.info("AsyncDocIntelligence closed")

    async def __aenter__(self) -> "AsyncDocIntelligence":
        return await self.initialize()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Knowledge Bases
    # ------------------------------------------------------------------

    async def create_knowledge_base(
        self,
        name: str,
        *,
        description: Optional[str] = None,
        system_prompt: Optional[str] = None,
        embedding_provider: Optional[str] = None,
        embedding_model: Optional[str] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        min_chunk_size: Optional[int] = None,
        chunking_strategy: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> KnowledgeBaseInfo:
        """Create a new isolated knowledge base."""
        await self.initialize()
        eff_emb_provider, eff_emb_model = self.providers.resolve_embedding(
            provider=embedding_provider, model=embedding_model
        )
        eff_llm_provider, eff_llm_model = self.providers.resolve_llm(
            provider=llm_provider, model=llm_model
        )
        eff_chunk_size = chunk_size or self.config.default_chunk_size
        eff_overlap = (
            chunk_overlap
            if chunk_overlap is not None
            else self.config.default_chunk_overlap
        )
        eff_min_chunk = (
            min_chunk_size
            if min_chunk_size is not None
            else self.config.default_min_chunk_size
        )
        eff_strategy = chunking_strategy or self.config.default_chunking_strategy
        if eff_overlap >= eff_chunk_size:
            raise ValidationError("chunk_overlap must be less than chunk_size")
        if eff_strategy not in ("recursive", "llm"):
            raise ValidationError("chunking_strategy must be 'recursive' or 'llm'")

        async with self.database.session() as session:
            kb = await self.kb_repo.create(
                session,
                name=name.strip(),
                description=description,
                system_prompt=system_prompt,
                embedding_provider=eff_emb_provider,
                embedding_model=eff_emb_model,
                llm_provider=eff_llm_provider,
                llm_model=eff_llm_model,
                chunk_size=eff_chunk_size,
                chunk_overlap=eff_overlap,
                min_chunk_size=eff_min_chunk,
                chunking_strategy=eff_strategy,
                metadata=metadata,
            )
            logger.info(
                "Created knowledge base id=%s name=%s (emb=%s/%s, llm=%s/%s)",
                kb.id,
                kb.name,
                eff_emb_provider,
                eff_emb_model,
                eff_llm_provider,
                eff_llm_model,
            )
            return _kb_to_schema(kb, doc_count=0)

    async def get_knowledge_base(self, kb_id: str) -> KnowledgeBaseInfo:
        """Get knowledge base details by ID."""
        await self.initialize()
        async with self.database.session() as session:
            kb = await self.kb_repo.get_or_raise(session, kb_id)
            doc_count = await self.kb_repo.count_documents(session, kb.id)
            return _kb_to_schema(kb, doc_count=doc_count)

    async def get_knowledge_base_by_name(
        self, name: str
    ) -> Optional[KnowledgeBaseInfo]:
        """Look up a knowledge base by exact name."""
        await self.initialize()
        async with self.database.session() as session:
            kb = await self.kb_repo.get_by_name(session, name)
            if kb is None:
                return None
            doc_count = await self.kb_repo.count_documents(session, kb.id)
            return _kb_to_schema(kb, doc_count=doc_count)

    async def list_knowledge_bases(self) -> List[KnowledgeBaseInfo]:
        """List all knowledge bases ordered by most recently created."""
        await self.initialize()
        async with self.database.session() as session:
            rows = await self.kb_repo.list_with_counts(session)
            return [_kb_to_schema(kb, doc_count=count) for kb, count in rows]

    async def update_knowledge_base(
        self,
        kb_id: str,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        system_prompt: Optional[str] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        min_chunk_size: Optional[int] = None,
        chunking_strategy: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> KnowledgeBaseInfo:
        """Update knowledge base configuration."""
        await self.initialize()
        if chunking_strategy is not None and chunking_strategy not in ("recursive", "llm"):
            raise ValidationError("chunking_strategy must be 'recursive' or 'llm'")

        resolved_provider = llm_provider
        resolved_model = llm_model
        if llm_provider is not None or llm_model is not None:
            p, m = self.providers.resolve_llm(
                provider=llm_provider, model=llm_model
            )
            if llm_provider is not None:
                resolved_provider = p
            elif infer_provider_from_model(llm_model):
                resolved_provider = p
            if llm_provider is not None and llm_model is None:
                resolved_model = m

        async with self.database.session() as session:
            kb = await self.kb_repo.update(
                session,
                kb_id,
                name=name.strip() if name is not None else None,
                description=description,
                system_prompt=system_prompt,
                llm_provider=resolved_provider,
                llm_model=resolved_model,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                min_chunk_size=min_chunk_size,
                chunking_strategy=chunking_strategy,
                metadata=metadata,
            )
            if kb.chunk_overlap >= kb.chunk_size:
                raise ValidationError("chunk_overlap must be less than chunk_size")
            doc_count = await self.kb_repo.count_documents(session, kb.id)
            return _kb_to_schema(kb, doc_count=doc_count)

    async def delete_knowledge_base(self, kb_id: str) -> None:
        """Delete a knowledge base and all its documents, vectors, and conversations."""
        await self.initialize()
        async with self.database.session() as session:
            await self.kb_repo.delete(session, kb_id)
            await self.vector_store.delete_knowledge_base(session, kb_id)
        self.file_storage.delete_kb_dir(kb_id)
        logger.info("Deleted knowledge base id=%s", kb_id)

    # ------------------------------------------------------------------
    # Agents
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_kb_ids(
        knowledge_base_id: Optional[str],
        knowledge_base_ids: Optional[Sequence[str]],
    ) -> Optional[List[str]]:
        if knowledge_base_id is None and knowledge_base_ids is None:
            return None
        merged: List[str] = []
        if knowledge_base_id:
            merged.append(knowledge_base_id)
        if knowledge_base_ids:
            for kb_id in knowledge_base_ids:
                if kb_id and kb_id not in merged:
                    merged.append(kb_id)
        return merged

    async def create_agent(
        self,
        name: str,
        *,
        system_prompt: str,
        description: Optional[str] = None,
        knowledge_base_id: Optional[str] = None,
        knowledge_base_ids: Optional[Sequence[str]] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        use_knowledge_base: bool = True,
        retrieval_limit: Optional[int] = None,
        min_similarity_score: Optional[float] = None,
        max_per_document: Optional[int] = None,
        default_filters: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AgentInfo:
        """Create a configurable AI agent with a system prompt and optional KB bindings."""
        await self.initialize()
        if not name or not name.strip():
            raise ValidationError("Agent name cannot be empty")
        if not system_prompt or not system_prompt.strip():
            raise ValidationError("Agent system_prompt cannot be empty")

        eff_provider = llm_provider
        eff_model = llm_model
        if llm_provider is not None or llm_model is not None:
            p, m = self.providers.resolve_llm(provider=llm_provider, model=llm_model)
            if llm_provider is not None:
                eff_provider = p
            elif infer_provider_from_model(llm_model):
                eff_provider = p
            if llm_provider is not None and llm_model is None:
                eff_model = m

        resolved_kbs = self._merge_kb_ids(knowledge_base_id, knowledge_base_ids) or []
        async with self.database.session() as session:
            agent = await self.agent_repo.create(
                session,
                name=name.strip(),
                system_prompt=system_prompt.strip(),
                description=description,
                knowledge_base_ids=resolved_kbs,
                llm_provider=eff_provider,
                llm_model=eff_model,
                temperature=(
                    temperature
                    if temperature is not None
                    else self.config.default_temperature
                ),
                max_tokens=max_tokens,
                use_knowledge_base=use_knowledge_base,
                retrieval_limit=(
                    retrieval_limit
                    if retrieval_limit is not None
                    else self.config.default_retrieval_limit
                ),
                min_similarity_score=(
                    min_similarity_score
                    if min_similarity_score is not None
                    else self.config.default_min_similarity_score
                ),
                max_per_document=(
                    max_per_document
                    if max_per_document is not None
                    else self.config.default_max_per_document
                ),
                default_filters=default_filters,
                metadata=metadata,
            )
            logger.info(
                "Created agent id=%s name=%s kb_count=%d",
                agent.id,
                agent.name,
                len(agent.knowledge_base_ids),
            )
            return _agent_to_schema(agent)

    async def get_agent(self, agent_id: str) -> AgentInfo:
        """Get agent configuration by ID."""
        await self.initialize()
        async with self.database.session() as session:
            agent = await self.agent_repo.get_or_raise(session, agent_id)
            return _agent_to_schema(agent)

    async def get_agent_by_name(self, name: str) -> Optional[AgentInfo]:
        """Look up an agent by exact name."""
        await self.initialize()
        async with self.database.session() as session:
            agent = await self.agent_repo.get_by_name(session, name)
            return _agent_to_schema(agent) if agent is not None else None

    async def list_agents(
        self, *, knowledge_base_id: Optional[str] = None
    ) -> List[AgentInfo]:
        """List all configured agents, optionally filtered by assigned KB."""
        await self.initialize()
        async with self.database.session() as session:
            agents = await self.agent_repo.list_agents(
                session, knowledge_base_id=knowledge_base_id
            )
            return [_agent_to_schema(a) for a in agents]

    async def update_agent(
        self,
        agent_id: str,
        *,
        name: Optional[str] = None,
        system_prompt: Optional[str] = None,
        description: Optional[str] = None,
        knowledge_base_id: Optional[str] = None,
        knowledge_base_ids: Optional[Sequence[str]] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        use_knowledge_base: Optional[bool] = None,
        retrieval_limit: Optional[int] = None,
        min_similarity_score: Optional[float] = None,
        max_per_document: Optional[int] = None,
        default_filters: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AgentInfo:
        """Update an agent's prompt, settings, or assigned knowledge bases."""
        await self.initialize()
        if system_prompt is not None and not system_prompt.strip():
            raise ValidationError("Agent system_prompt cannot be empty")
        eff_provider = llm_provider
        eff_model = llm_model
        if llm_provider is not None or llm_model is not None:
            p, m = self.providers.resolve_llm(provider=llm_provider, model=llm_model)
            if llm_provider is not None:
                eff_provider = p
            elif infer_provider_from_model(llm_model):
                eff_provider = p
            if llm_provider is not None and llm_model is None:
                eff_model = m
        resolved_kbs = self._merge_kb_ids(knowledge_base_id, knowledge_base_ids)

        async with self.database.session() as session:
            agent = await self.agent_repo.update(
                session,
                agent_id,
                name=name.strip() if name is not None else None,
                description=description,
                system_prompt=(
                    system_prompt.strip() if system_prompt is not None else None
                ),
                knowledge_base_ids=resolved_kbs,
                llm_provider=eff_provider,
                llm_model=eff_model,
                temperature=temperature,
                max_tokens=max_tokens,
                use_knowledge_base=use_knowledge_base,
                retrieval_limit=retrieval_limit,
                min_similarity_score=min_similarity_score,
                max_per_document=max_per_document,
                default_filters=default_filters,
                metadata=metadata,
            )
            logger.info(
                "Updated agent id=%s name=%s kb_count=%d",
                agent.id,
                agent.name,
                len(agent.knowledge_base_ids),
            )
            return _agent_to_schema(agent)

    async def assign_knowledge_base(self, agent_id: str, kb_id: str) -> AgentInfo:
        """Attach a knowledge base to an agent."""
        await self.initialize()
        async with self.database.session() as session:
            agent = await self.agent_repo.attach_knowledge_base(session, agent_id, kb_id)
            return _agent_to_schema(agent)

    async def unassign_knowledge_base(self, agent_id: str, kb_id: str) -> AgentInfo:
        """Detach a knowledge base from an agent."""
        await self.initialize()
        async with self.database.session() as session:
            agent = await self.agent_repo.detach_knowledge_base(session, agent_id, kb_id)
            return _agent_to_schema(agent)

    async def delete_agent(self, agent_id: str) -> None:
        """Delete an agent (existing conversations retain history with agent_id=None)."""
        await self.initialize()
        async with self.database.session() as session:
            await self.agent_repo.delete(session, agent_id)
        logger.info("Deleted agent id=%s", agent_id)

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------

    def _read_source(
        self,
        source: Union[Path, str, bytes, BinaryIO],
        filename: Optional[str],
    ) -> tuple:
        if isinstance(source, (Path, str)):
            path = Path(source)
            if not path.exists() or not path.is_file():
                raise FileNotFoundError(f"Document file not found: {path}")
            return path.read_bytes(), filename or path.name
        if isinstance(source, (bytes, bytearray)):
            return bytes(source), filename or "document.txt"
        if hasattr(source, "read"):
            raw = source.read()
            if isinstance(raw, str):
                raw = raw.encode("utf-8")
            inferred = getattr(source, "name", None)
            resolved_name = filename or (Path(inferred).name if inferred else "document.txt")
            return raw, resolved_name
        raise ValidationError(f"Unsupported document source type: {type(source)}")

    async def upload_document(
        self,
        kb_id: str,
        source: Union[Path, str, bytes, BinaryIO],
        *,
        filename: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        chunking_strategy: Optional[str] = None,
        deduplicate: bool = True,
    ) -> DocumentInfo:
        """Upload, chunk, and index a document into a knowledge base."""
        await self.initialize()
        data, resolved_name = self._read_source(source, filename)

        async with self.database.session() as session:
            kb = await self.kb_repo.get_or_raise(session, kb_id)
            doc, is_dup = await self.ingestion_pipeline.create_pending_document(
                session,
                knowledge_base_id=kb.id,
                filename=resolved_name,
                data=data,
                metadata=metadata,
                deduplicate=deduplicate,
            )
            if is_dup:
                chunk_count = await self.doc_repo.count_chunks(session, doc.id)
                return _doc_to_schema(doc, chunk_count=chunk_count, deduplicated=True)

            doc_id = doc.id
            stored_on_disk = self.file_storage.enabled and not doc.file_path.startswith(
                "memory://"
            )

        process_data: Optional[bytes] = None if stored_on_disk else data
        del data

        # Run processing in a dedicated session so failure status persists cleanly
        try:
            async with self.database.session() as session:
                kb = await self.kb_repo.get_or_raise(session, kb_id)
                doc = await self.doc_repo.get_or_raise(session, doc_id, kb_id)
                chunk_count = await self.ingestion_pipeline.process_document_bytes(
                    session,
                    kb=kb,
                    doc=doc,
                    data=process_data,
                    chunking_strategy=chunking_strategy,
                    extra_metadata=metadata,
                )
                return _doc_to_schema(doc, chunk_count=chunk_count, deduplicated=False)
        except Exception as exc:
            logger.error(
                "Document ingestion failed doc_id=%s kb_id=%s filename=%s: %s",
                doc_id,
                kb_id,
                resolved_name,
                exc,
            )
            async with self.database.session() as err_session:
                failed_doc = await self.doc_repo.get(err_session, doc_id)
                if failed_doc is not None:
                    failed_doc.status = "failed"
                    failed_doc.error_message = str(exc)
            raise

    async def schedule_document_upload(
        self,
        kb_id: str,
        source: Union[Path, str, bytes, BinaryIO],
        *,
        filename: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        deduplicate: bool = True,
    ) -> tuple:
        """
        Persist a pending document and return (DocumentInfo, raw_bytes, should_process).
        Useful when queuing background ingestion tasks in web servers.
        """
        await self.initialize()
        data, resolved_name = self._read_source(source, filename)
        async with self.database.session() as session:
            doc, is_dup = await self.ingestion_pipeline.create_pending_document(
                session,
                knowledge_base_id=kb_id,
                filename=resolved_name,
                data=data,
                metadata=metadata,
                deduplicate=deduplicate,
            )
            chunk_count = await self.doc_repo.count_chunks(session, doc.id) if is_dup else 0
            info = _doc_to_schema(doc, chunk_count=chunk_count, deduplicated=is_dup)
            stored_on_disk = self.file_storage.enabled and not doc.file_path.startswith(
                "memory://"
            )
            return info, (None if stored_on_disk else data), (not is_dup)

    async def process_pending_document(
        self,
        kb_id: str,
        doc_id: str,
        data: Optional[bytes] = None,
        *,
        chunking_strategy: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> DocumentInfo:
        """Finish ingesting a previously scheduled pending document."""
        await self.initialize()
        try:
            async with self.database.session() as session:
                kb = await self.kb_repo.get_or_raise(session, kb_id)
                doc = await self.doc_repo.get_or_raise(session, doc_id, kb_id)
                chunk_count = await self.ingestion_pipeline.process_document_bytes(
                    session,
                    kb=kb,
                    doc=doc,
                    data=data,
                    chunking_strategy=chunking_strategy,
                    extra_metadata=extra_metadata,
                )
                return _doc_to_schema(doc, chunk_count=chunk_count)
        except Exception as exc:
            async with self.database.session() as err_session:
                failed_doc = await self.doc_repo.get(err_session, doc_id)
                if failed_doc is not None:
                    failed_doc.status = "failed"
                    failed_doc.error_message = str(exc)
            raise

    async def upload_text(
        self,
        kb_id: str,
        text: str,
        *,
        title: str = "note.txt",
        metadata: Optional[Dict[str, Any]] = None,
        chunking_strategy: Optional[str] = None,
        deduplicate: bool = True,
    ) -> DocumentInfo:
        """Upload raw text content directly into a knowledge base."""
        if not text or not text.strip():
            raise ValidationError("Text content cannot be empty")
        filename = title if Path(title).suffix else f"{title}.txt"
        return await self.upload_document(
            kb_id,
            text.encode("utf-8"),
            filename=filename,
            metadata=metadata,
            chunking_strategy=chunking_strategy,
            deduplicate=deduplicate,
        )

    async def ingest_directory(
        self,
        kb_id: str,
        directory: Union[Path, str],
        *,
        recursive: bool = False,
        extensions: Optional[Iterable[str]] = None,
        deduplicate: bool = True,
    ) -> List[DocumentInfo]:
        """Ingest all supported documents from a directory into a knowledge base."""
        dir_path = Path(directory)
        if not dir_path.exists() or not dir_path.is_dir():
            raise FileNotFoundError(f"Directory not found: {dir_path}")

        allowed = (
            {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
            if extensions is not None
            else None
        )
        iterator = dir_path.rglob("*") if recursive else dir_path.iterdir()
        files = sorted(
            p
            for p in iterator
            if p.is_file()
            and self.extractor.supports(p.name)
            and (allowed is None or p.suffix.lower() in allowed)
        )

        logger.info(
            "Ingesting %d files from directory=%s into kb_id=%s",
            len(files),
            dir_path,
            kb_id,
        )
        results: List[DocumentInfo] = []
        for file_path in files:
            results.append(
                await self.upload_document(
                    kb_id, file_path, deduplicate=deduplicate
                )
            )
        return results

    async def list_documents(self, kb_id: str) -> List[DocumentInfo]:
        """List all documents in a knowledge base."""
        await self.initialize()
        async with self.database.session() as session:
            await self.kb_repo.get_or_raise(session, kb_id)
            rows = await self.doc_repo.list_by_kb(session, kb_id)
            return [_doc_to_schema(doc, chunk_count=cnt) for doc, cnt in rows]

    async def get_document(
        self, document_id: str, kb_id: Optional[str] = None
    ) -> DocumentInfo:
        """Get document details and chunk count."""
        await self.initialize()
        async with self.database.session() as session:
            doc = await self.doc_repo.get_or_raise(
                session, document_id, knowledge_base_id=kb_id
            )
            cnt = await self.doc_repo.count_chunks(session, doc.id)
            return _doc_to_schema(doc, chunk_count=cnt)

    async def delete_document(
        self, document_id: str, kb_id: Optional[str] = None
    ) -> None:
        """Delete a document, its chunks/embeddings, and any stored raw file."""
        await self.initialize()
        async with self.database.session() as session:
            doc = await self.doc_repo.delete(
                session, document_id, knowledge_base_id=kb_id
            )
            actual_kb_id = doc.knowledge_base_id
            stored_path = doc.file_path
            await self.vector_store.delete_document(session, actual_kb_id, document_id)
        self.file_storage.delete_file(stored_path)
        logger.info("Deleted document id=%s kb_id=%s", document_id, actual_kb_id)

    # ------------------------------------------------------------------
    # Search & Chat
    # ------------------------------------------------------------------

    async def search(
        self,
        kb_id: str,
        query: str,
        *,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
        max_per_document: Optional[int] = None,
    ) -> SearchResponse:
        """Perform semantic vector search within a single knowledge base."""
        await self.initialize()
        async with self.database.session() as session:
            return await self.search_service.search(
                session,
                knowledge_base_id=kb_id,
                query=query,
                limit=limit,
                min_score=min_score,
                filters=filters,
                max_per_document=max_per_document,
            )

    async def chat(
        self,
        kb_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        *,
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
        """Chat with AI grounded in a specific knowledge base (optionally via an Agent)."""
        await self.initialize()
        async with self.database.session() as session:
            return await self.rag_service.chat(
                session,
                knowledge_base_id=kb_id,
                messages=messages,
                agent_id=agent_id,
                conversation_id=conversation_id,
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

    async def chat_stream(
        self,
        kb_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        *,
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
        """Stream AI chat tokens grounded in a specific knowledge base."""
        await self.initialize()
        async for chunk in self.rag_service.chat_stream(
            knowledge_base_id=kb_id,
            messages=messages,
            agent_id=agent_id,
            conversation_id=conversation_id,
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

    async def chat_with_agent(
        self,
        agent_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        *,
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
        """Chat with a configured Agent within its assigned knowledge base(s)."""
        await self.initialize()
        async with self.database.session() as session:
            return await self.rag_service.chat_with_agent(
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

    async def chat_with_agent_stream(
        self,
        agent_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        *,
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
        """Stream AI chat tokens for a configured Agent."""
        await self.initialize()
        async for chunk in self.rag_service.chat_with_agent_stream(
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

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------

    async def _build_conversation_summaries(
        self, session, conversations
    ) -> List[ConversationSummary]:
        if not conversations:
            return []
        stats = await self.conv_repo.get_summary_stats(
            session,
            [conv.id for conv in conversations],
            preview_length=self.config.message_preview_length,
        )
        summaries: List[ConversationSummary] = []
        for conv in conversations:
            msg_count, preview = stats.get(conv.id, (0, "No messages"))
            summaries.append(
                ConversationSummary(
                    conversation_id=conv.id,
                    knowledge_base_id=conv.knowledge_base_id,
                    agent_id=conv.agent_id,
                    title=conv.title,
                    created_at=conv.created_at,
                    updated_at=conv.updated_at,
                    message_count=msg_count,
                    preview=preview,
                )
            )
        return summaries

    async def list_conversations(self, kb_id: str) -> List[ConversationSummary]:
        """List conversations belonging to a knowledge base."""
        await self.initialize()
        async with self.database.session() as session:
            await self.kb_repo.get_or_raise(session, kb_id)
            conversations = await self.conv_repo.list_by_kb(session, kb_id)
            return await self._build_conversation_summaries(session, conversations)

    async def list_agent_conversations(
        self, agent_id: str
    ) -> List[ConversationSummary]:
        """List conversations belonging to an agent."""
        await self.initialize()
        async with self.database.session() as session:
            await self.agent_repo.get_or_raise(session, agent_id)
            conversations = await self.conv_repo.list_by_agent(session, agent_id)
            return await self._build_conversation_summaries(session, conversations)

    async def get_conversation(
        self,
        conversation_id: str,
        kb_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> ConversationDetail:
        """Retrieve a conversation and all its messages."""
        await self.initialize()
        async with self.database.session() as session:
            conv = await self.conv_repo.get_or_raise(
                session, conversation_id, knowledge_base_id=kb_id, agent_id=agent_id
            )
            msgs = await self.conv_repo.get_messages(session, conv.id)
            return ConversationDetail(
                conversation_id=conv.id,
                knowledge_base_id=conv.knowledge_base_id,
                agent_id=conv.agent_id,
                title=conv.title,
                created_at=conv.created_at,
                updated_at=conv.updated_at,
                messages=[
                    MessageInfo(
                        id=m.id,
                        role=m.role,
                        content=m.content,
                        created_at=m.created_at,
                        metadata=m.meta_data or {},
                    )
                    for m in msgs
                ],
            )

    async def delete_conversation(
        self,
        conversation_id: str,
        kb_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> None:
        """Delete a conversation and its messages."""
        await self.initialize()
        async with self.database.session() as session:
            await self.conv_repo.delete(
                session, conversation_id, knowledge_base_id=kb_id, agent_id=agent_id
            )


class DocIntelligence:
    """Synchronous facade over AsyncDocIntelligence for scripts and notebooks."""

    def __init__(
        self,
        config: Optional[DocIntelligenceConfig] = None,
        *,
        openai_client: Optional[AsyncOpenAI] = None,
        gemini_http_client: Optional[httpx.AsyncClient] = None,
        provider_registry: Optional[ProviderRegistry] = None,
        database: Optional[Database] = None,
        engine: Optional[AsyncEngine] = None,
        session_factory: Optional[async_sessionmaker] = None,
        vector_store: Optional[BaseVectorStore] = None,
        **config_overrides,
    ) -> None:
        self._async_client = AsyncDocIntelligence(
            config=config,
            openai_client=openai_client,
            gemini_http_client=gemini_http_client,
            provider_registry=provider_registry,
            database=database,
            engine=engine,
            session_factory=session_factory,
            vector_store=vector_store,
            **config_overrides,
        )
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop, name="doc-intelligence-loop", daemon=True
        )
        self._thread.start()
        self._run(self._async_client.initialize())

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run(self, coro):
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    def close(self) -> None:
        if self._loop.is_running():
            try:
                self._run(self._async_client.close())
            finally:
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join(timeout=5)
            self._loop.close()

    def __enter__(self) -> "DocIntelligence":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def create_knowledge_base(self, name: str, **kwargs) -> KnowledgeBaseInfo:
        return self._run(self._async_client.create_knowledge_base(name, **kwargs))

    def get_knowledge_base(self, kb_id: str) -> KnowledgeBaseInfo:
        return self._run(self._async_client.get_knowledge_base(kb_id))

    def get_knowledge_base_by_name(self, name: str) -> Optional[KnowledgeBaseInfo]:
        return self._run(self._async_client.get_knowledge_base_by_name(name))

    def list_knowledge_bases(self) -> List[KnowledgeBaseInfo]:
        return self._run(self._async_client.list_knowledge_bases())

    def update_knowledge_base(self, kb_id: str, **kwargs) -> KnowledgeBaseInfo:
        return self._run(self._async_client.update_knowledge_base(kb_id, **kwargs))

    def delete_knowledge_base(self, kb_id: str) -> None:
        self._run(self._async_client.delete_knowledge_base(kb_id))

    def create_agent(self, name: str, *, system_prompt: str, **kwargs) -> AgentInfo:
        return self._run(
            self._async_client.create_agent(name, system_prompt=system_prompt, **kwargs)
        )

    def get_agent(self, agent_id: str) -> AgentInfo:
        return self._run(self._async_client.get_agent(agent_id))

    def get_agent_by_name(self, name: str) -> Optional[AgentInfo]:
        return self._run(self._async_client.get_agent_by_name(name))

    def list_agents(self, *, knowledge_base_id: Optional[str] = None) -> List[AgentInfo]:
        return self._run(
            self._async_client.list_agents(knowledge_base_id=knowledge_base_id)
        )

    def update_agent(self, agent_id: str, **kwargs) -> AgentInfo:
        return self._run(self._async_client.update_agent(agent_id, **kwargs))

    def assign_knowledge_base(self, agent_id: str, kb_id: str) -> AgentInfo:
        return self._run(self._async_client.assign_knowledge_base(agent_id, kb_id))

    def unassign_knowledge_base(self, agent_id: str, kb_id: str) -> AgentInfo:
        return self._run(self._async_client.unassign_knowledge_base(agent_id, kb_id))

    def delete_agent(self, agent_id: str) -> None:
        self._run(self._async_client.delete_agent(agent_id))

    def upload_document(
        self, kb_id: str, source: Union[Path, str, bytes, BinaryIO], **kwargs
    ) -> DocumentInfo:
        return self._run(self._async_client.upload_document(kb_id, source, **kwargs))

    def upload_text(self, kb_id: str, text: str, **kwargs) -> DocumentInfo:
        return self._run(self._async_client.upload_text(kb_id, text, **kwargs))

    def ingest_directory(
        self, kb_id: str, directory: Union[Path, str], **kwargs
    ) -> List[DocumentInfo]:
        return self._run(
            self._async_client.ingest_directory(kb_id, directory, **kwargs)
        )

    def list_documents(self, kb_id: str) -> List[DocumentInfo]:
        return self._run(self._async_client.list_documents(kb_id))

    def get_document(
        self, document_id: str, kb_id: Optional[str] = None
    ) -> DocumentInfo:
        return self._run(self._async_client.get_document(document_id, kb_id=kb_id))

    def delete_document(self, document_id: str, kb_id: Optional[str] = None) -> None:
        self._run(self._async_client.delete_document(document_id, kb_id=kb_id))

    def search(self, kb_id: str, query: str, **kwargs) -> SearchResponse:
        return self._run(self._async_client.search(kb_id, query, **kwargs))

    def chat(
        self,
        kb_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        **kwargs,
    ) -> ChatResponse:
        return self._run(self._async_client.chat(kb_id, messages, **kwargs))

    def _stream_iter(self, async_iter_factory) -> Iterator[ChatStreamChunk]:
        q: queue.SimpleQueue = queue.SimpleQueue()
        sentinel = object()

        async def _produce() -> None:
            try:
                async for item in async_iter_factory():
                    q.put((None, item))
            except Exception as exc:
                q.put((exc, None))
            finally:
                q.put((None, sentinel))

        asyncio.run_coroutine_threadsafe(_produce(), self._loop)
        while True:
            exc, item = q.get()
            if exc is not None:
                raise exc
            if item is sentinel:
                break
            yield item

    def chat_stream(
        self,
        kb_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        **kwargs,
    ) -> Iterator[ChatStreamChunk]:
        """Synchronously iterate over streaming chat chunks."""
        return self._stream_iter(
            lambda: self._async_client.chat_stream(kb_id, messages, **kwargs)
        )

    def chat_with_agent(
        self,
        agent_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        **kwargs,
    ) -> ChatResponse:
        return self._run(
            self._async_client.chat_with_agent(agent_id, messages, **kwargs)
        )

    def chat_with_agent_stream(
        self,
        agent_id: str,
        messages: Union[str, Sequence[Union[ChatMessage, Dict[str, str]]]],
        **kwargs,
    ) -> Iterator[ChatStreamChunk]:
        """Synchronously iterate over streaming chat chunks for an Agent."""
        return self._stream_iter(
            lambda: self._async_client.chat_with_agent_stream(
                agent_id, messages, **kwargs
            )
        )

    def list_conversations(self, kb_id: str) -> List[ConversationSummary]:
        return self._run(self._async_client.list_conversations(kb_id))

    def list_agent_conversations(self, agent_id: str) -> List[ConversationSummary]:
        return self._run(self._async_client.list_agent_conversations(agent_id))

    def get_conversation(
        self,
        conversation_id: str,
        kb_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> ConversationDetail:
        return self._run(
            self._async_client.get_conversation(
                conversation_id, kb_id=kb_id, agent_id=agent_id
            )
        )

    def delete_conversation(
        self,
        conversation_id: str,
        kb_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> None:
        self._run(
            self._async_client.delete_conversation(
                conversation_id, kb_id=kb_id, agent_id=agent_id
            )
        )
