"""KB-scoped semantic search service."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.config import DocIntelligenceConfig
from doc_intelligence.db.vector_store import BaseVectorStore
from doc_intelligence.exceptions import ValidationError
from doc_intelligence.ingestion.embeddings import EmbeddingService
from doc_intelligence.repositories.knowledge_base_repo import KnowledgeBaseRepository
from doc_intelligence.schemas import DocumentChunk, SearchResponse

logger = logging.getLogger(__name__)


class SearchService:
    """Semantic vector search scoped to a specific Knowledge Base."""

    def __init__(
        self,
        *,
        config: DocIntelligenceConfig,
        kb_repo: KnowledgeBaseRepository,
        embedding_service: EmbeddingService,
        vector_store: BaseVectorStore,
    ) -> None:
        self.config = config
        self.kb_repo = kb_repo
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    async def search(
        self,
        session: AsyncSession,
        *,
        knowledge_base_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
        max_per_document: Optional[int] = None,
    ) -> SearchResponse:
        """Search for similar chunks inside a knowledge base."""
        if not query or not query.strip():
            raise ValidationError("Query cannot be empty")

        kb = await self.kb_repo.get_or_raise(session, knowledge_base_id)
        query_vector = await self.embedding_service.generate_embedding(
            query, model=kb.embedding_model, provider=kb.embedding_provider
        )
        query_arr = np.asarray(query_vector, dtype=np.float32)

        effective_limit = (
            limit if limit is not None else self.config.default_retrieval_limit
        )
        effective_min_score = (
            min_score
            if min_score is not None
            else self.config.default_min_similarity_score
        )

        raw_results = await self.vector_store.search(
            session=session,
            knowledge_base_id=kb.id,
            query_embedding=query_arr,
            limit=effective_limit,
            min_score=effective_min_score,
            filters=filters,
            max_per_document=max_per_document,
        )

        chunks = [
            DocumentChunk(
                chunk_id=row["chunk_id"],
                text=row["text"],
                metadata={
                    "document_id": row.get("document_id"),
                    "document_filename": row.get("document_filename"),
                    "knowledge_base_id": row.get("knowledge_base_id"),
                    "chunk_index": row.get("chunk_index"),
                    **row.get("metadata", {}),
                },
                similarity_score=row.get("similarity_score"),
            )
            for row in raw_results
        ]

        logger.info(
            "Search kb=%s returned %d chunk(s) (limit=%d, min_score=%.2f)",
            kb.id,
            len(chunks),
            effective_limit,
            effective_min_score,
        )
        return SearchResponse(
            knowledge_base_id=kb.id,
            query=query,
            results=chunks,
            total_found=len(chunks),
        )
