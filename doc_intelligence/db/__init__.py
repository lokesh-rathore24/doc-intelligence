"""Database engine, models, and vector index adapters for Document Intelligence."""

from doc_intelligence.db.backends import PgVectorStore, QdrantVectorStore
from doc_intelligence.db.database import Database, normalize_async_database_url
from doc_intelligence.db.models import (
    Agent,
    AgentKnowledgeBase,
    Base,
    Chunk,
    Conversation,
    Document,
    Embedding,
    KnowledgeBase,
    Message,
)
from doc_intelligence.db.vector_store import (
    BaseVectorStore,
    SQLAlchemyVectorStore,
    VectorStore,
)

__all__ = [
    "Agent",
    "AgentKnowledgeBase",
    "Base",
    "BaseVectorStore",
    "Chunk",
    "Conversation",
    "Database",
    "Document",
    "Embedding",
    "KnowledgeBase",
    "Message",
    "PgVectorStore",
    "QdrantVectorStore",
    "SQLAlchemyVectorStore",
    "VectorStore",
    "normalize_async_database_url",
]
