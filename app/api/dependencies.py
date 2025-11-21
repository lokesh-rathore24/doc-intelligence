from fastapi import Depends

from app.db.vector_store import VectorStore
from app.services.conversation_service import ConversationService
from app.services.embedding_service import EmbeddingService
from app.services.rag_service import RAGService
from app.services.search_service import SearchService
from app.services.storage_service import DocumentStorageService


def get_embedding_service() -> EmbeddingService:
    """Dependency to get embedding service."""
    return EmbeddingService()


def get_storage_service() -> DocumentStorageService:
    """Dependency to get storage service."""
    return DocumentStorageService()


def get_conversation_service() -> ConversationService:
    """Dependency to get conversation service."""
    return ConversationService()


def get_vector_store(
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> VectorStore:
    """Dependency to get vector store."""
    return VectorStore(embedding_service)


def get_rag_service(
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: VectorStore = Depends(get_vector_store),
    storage_service: DocumentStorageService = Depends(get_storage_service),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> RAGService:
    """Dependency to get RAG service."""
    return RAGService(
        embedding_service, vector_store, storage_service, conversation_service
    )


def get_search_service(
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: VectorStore = Depends(get_vector_store),
) -> SearchService:
    """Dependency to get search service."""
    return SearchService(embedding_service, vector_store)
