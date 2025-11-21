from fastapi import Depends

from app.db.vector_store import VectorStore
from app.services.embedding_service import EmbeddingService
from app.services.rag_service import RAGService
from app.services.storage_service import DocumentStorageService


def get_embedding_service() -> EmbeddingService:
    """Dependency to get embedding service."""
    return EmbeddingService()


def get_storage_service() -> DocumentStorageService:
    """Dependency to get storage service."""
    return DocumentStorageService()


def get_vector_store(
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> VectorStore:
    """Dependency to get vector store."""
    return VectorStore(embedding_service)


def get_rag_service(
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: VectorStore = Depends(get_vector_store),
    storage_service: DocumentStorageService = Depends(get_storage_service),
) -> RAGService:
    """Dependency to get RAG service."""
    return RAGService(embedding_service, vector_store, storage_service)

