"""Service for performing semantic vector search on document chunks."""

import logging
from typing import Dict, Optional

import numpy as np

from app.api.models import DocumentChunk, SearchResponse
from app.constants import DEFAULT_MIN_SIMILARITY_SCORE, DEFAULT_RETRIEVAL_LIMIT
from app.db.vector_store import VectorStore
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class SearchService:
    """Service for performing vector search operations."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ):
        """
        Initialize the search service.

        Args:
            embedding_service: Service for generating embeddings
            vector_store: Vector store for similarity search
        """
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    async def search_documents(
        self,
        query: str,
        limit: int = DEFAULT_RETRIEVAL_LIMIT,
        min_score: float = DEFAULT_MIN_SIMILARITY_SCORE,
        filters: Optional[Dict] = None,
    ) -> SearchResponse:
        """
        Search for similar document chunks using vector search.

        Args:
            query: Search query text
            limit: Maximum number of results to return
            min_score: Minimum similarity score threshold
            filters: Optional metadata filters

        Returns:
            SearchResponse with query, results, and total_found

        Raises:
            ValueError: If query is empty
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        # Generate query embedding
        query_embedding = self.embedding_service.generate_embedding(query)
        query_embedding_array = np.array(query_embedding, dtype=np.float32)

        # Search
        results = await self.vector_store.search(
            query_embedding=query_embedding_array,
            limit=limit,
            min_score=min_score,
            filters=filters,
        )

        # Format results
        document_chunks = [
            DocumentChunk(
                chunk_id=result["chunk_id"],
                text=result["text"],
                metadata={
                    "document_id": result.get("document_id"),
                    "document_filename": result.get("document_filename"),
                    "chunk_index": result.get("chunk_index"),
                    **result.get("metadata", {}),
                },
                similarity_score=result.get("similarity_score"),
            )
            for result in results
        ]

        return SearchResponse(
            query=query,
            results=document_chunks,
            total_found=len(document_chunks),
        )
