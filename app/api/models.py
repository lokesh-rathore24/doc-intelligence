"""FastAPI schemas for Document Intelligence REST endpoints."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field

from doc_intelligence.schemas import (
    AgentChatRequest,
    AgentCreate,
    AgentInfo,
    AgentListResponse,
    AgentUpdate,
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
    DocumentSummaryResponse,
    KnowledgeBaseCreate,
    KnowledgeBaseInfo,
    KnowledgeBaseUpdate,
    MessageInfo,
    SearchRequest,
    SearchResponse,
    SourceCitation,
    StructuredExtractRequest,
)


class KnowledgeBaseListResponse(BaseModel):
    """Response listing all knowledge bases."""

    total: int
    knowledge_bases: List[KnowledgeBaseInfo] = Field(default_factory=list)


class UploadDocumentsResponse(BaseModel):
    """Response returned after uploading one or more documents."""

    knowledge_base_id: str
    uploaded: int
    documents: List[DocumentInfo] = Field(default_factory=list)


class DeleteResponse(BaseModel):
    """Confirmation response for resource deletions."""

    deleted: bool = True
    id: str
    resource: str


__all__ = [
    "AgentChatRequest",
    "AgentCreate",
    "AgentInfo",
    "AgentListResponse",
    "AgentUpdate",
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "ChatStreamChunk",
    "ConversationDetail",
    "ConversationListResponse",
    "ConversationSummary",
    "DeleteResponse",
    "DocumentChunk",
    "DocumentInfo",
    "DocumentListResponse",
    "DocumentSummaryResponse",
    "KnowledgeBaseCreate",
    "KnowledgeBaseInfo",
    "KnowledgeBaseListResponse",
    "KnowledgeBaseUpdate",
    "MessageInfo",
    "SearchRequest",
    "SearchResponse",
    "SourceCitation",
    "StructuredExtractRequest",
    "UploadDocumentsResponse",
]
