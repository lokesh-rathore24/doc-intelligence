"""Document Intelligence Library: Knowledge Bases, Document Ingestion, and AI Chat."""

from doc_intelligence.client import AsyncDocIntelligence, DocIntelligence
from doc_intelligence.config import DocIntelligenceConfig
from doc_intelligence.db import (
    Base,
    BaseVectorStore,
    Database,
    SQLAlchemyVectorStore,
    VectorStore,
    normalize_async_database_url,
)
from doc_intelligence.exceptions import (
    ConfigurationError,
    ConflictError,
    DocIntelligenceError,
    ExtractionError,
    NotFoundError,
    UnsupportedFileError,
    ValidationError,
)
from doc_intelligence.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ChatStreamChunk,
    ConversationDetail,
    ConversationListResponse,
    ConversationSummary,
    DocumentChunk,
    DocumentInfo,
    DocumentListResponse,
    KnowledgeBaseCreate,
    KnowledgeBaseInfo,
    KnowledgeBaseUpdate,
    MessageInfo,
    SearchRequest,
    SearchResponse,
    SourceCitation,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AsyncDocIntelligence",
    "Base",
    "BaseVectorStore",
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "ChatStreamChunk",
    "ConfigurationError",
    "ConflictError",
    "ConversationDetail",
    "ConversationListResponse",
    "ConversationSummary",
    "Database",
    "DocIntelligence",
    "DocIntelligenceConfig",
    "DocIntelligenceError",
    "DocumentChunk",
    "DocumentInfo",
    "DocumentListResponse",
    "ExtractionError",
    "KnowledgeBaseCreate",
    "KnowledgeBaseInfo",
    "KnowledgeBaseUpdate",
    "MessageInfo",
    "NotFoundError",
    "SQLAlchemyVectorStore",
    "SearchRequest",
    "SearchResponse",
    "SourceCitation",
    "UnsupportedFileError",
    "ValidationError",
    "VectorStore",
    "normalize_async_database_url",
]
