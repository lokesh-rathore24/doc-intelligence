"""Document Intelligence Library: Knowledge Bases, Document Ingestion, and AI Chat."""

import logging as _logging

from doc_intelligence.client import AsyncDocIntelligence, DocIntelligence
from doc_intelligence.config import DocIntelligenceConfig
from doc_intelligence.logging import (
    configure_logging,
    get_logger,
    redact_database_url,
)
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
    ProviderError,
    UnsupportedFileError,
    ValidationError,
)
from doc_intelligence.providers import (
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_LLM_MODELS,
    SUPPORTED_PROVIDERS,
    BaseModelProvider,
    GeminiProvider,
    OpenAIProvider,
    ProviderRegistry,
)
from doc_intelligence.schemas import (
    AgentCreate,
    AgentInfo,
    AgentListResponse,
    AgentUpdate,
    AgentChatRequest,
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

_logging.getLogger(__name__).addHandler(_logging.NullHandler())

__all__ = [
    "__version__",
    "AgentChatRequest",
    "AgentCreate",
    "AgentInfo",
    "AgentListResponse",
    "AgentUpdate",
    "AsyncDocIntelligence",
    "Base",
    "BaseModelProvider",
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
    "DEFAULT_EMBEDDING_MODELS",
    "DEFAULT_LLM_MODELS",
    "Database",
    "DocIntelligence",
    "DocIntelligenceConfig",
    "DocIntelligenceError",
    "DocumentChunk",
    "DocumentInfo",
    "DocumentListResponse",
    "ExtractionError",
    "GeminiProvider",
    "KnowledgeBaseCreate",
    "KnowledgeBaseInfo",
    "KnowledgeBaseUpdate",
    "MessageInfo",
    "NotFoundError",
    "OpenAIProvider",
    "ProviderError",
    "ProviderRegistry",
    "SQLAlchemyVectorStore",
    "SUPPORTED_PROVIDERS",
    "SearchRequest",
    "SearchResponse",
    "SourceCitation",
    "UnsupportedFileError",
    "ValidationError",
    "VectorStore",
    "configure_logging",
    "get_logger",
    "normalize_async_database_url",
    "redact_database_url",
]
