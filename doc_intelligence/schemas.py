"""Pydantic schemas shared across the Document Intelligence SDK and REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class KnowledgeBaseCreate(BaseModel):
    """Payload to create a new knowledge base."""

    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = None
    system_prompt: Optional[str] = None
    embedding_provider: Optional[Literal["openai", "gemini"]] = None
    embedding_model: Optional[str] = None
    llm_provider: Optional[Literal["openai", "gemini"]] = None
    llm_model: Optional[str] = None
    chunk_size: Optional[int] = Field(default=None, gt=0)
    chunk_overlap: Optional[int] = Field(default=None, ge=0)
    min_chunk_size: Optional[int] = Field(default=None, ge=0)
    chunking_strategy: Optional[Literal["recursive", "llm"]] = None
    metadata: Optional[Dict[str, Any]] = None


class KnowledgeBaseUpdate(BaseModel):
    """Payload to update an existing knowledge base."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    description: Optional[str] = None
    system_prompt: Optional[str] = None
    llm_provider: Optional[Literal["openai", "gemini"]] = None
    llm_model: Optional[str] = None
    chunk_size: Optional[int] = Field(default=None, gt=0)
    chunk_overlap: Optional[int] = Field(default=None, ge=0)
    min_chunk_size: Optional[int] = Field(default=None, ge=0)
    chunking_strategy: Optional[Literal["recursive", "llm"]] = None
    metadata: Optional[Dict[str, Any]] = None


class KnowledgeBaseInfo(BaseModel):
    """Representation of a knowledge base."""

    id: str
    name: str
    description: Optional[str] = None
    system_prompt: Optional[str] = None
    embedding_provider: str = "openai"
    embedding_model: str
    llm_provider: str = "openai"
    llm_model: str
    chunk_size: int
    chunk_overlap: int
    min_chunk_size: int
    chunking_strategy: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    document_count: int = 0
    created_at: datetime
    updated_at: datetime


class AgentCreate(BaseModel):
    """Payload to create a configurable AI Agent bound to Knowledge Base(s)."""

    name: str = Field(..., min_length=1, max_length=200)
    system_prompt: str = Field(..., min_length=1)
    description: Optional[str] = None
    knowledge_base_id: Optional[str] = Field(
        default=None,
        description="Single knowledge base ID convenience field (merged with knowledge_base_ids).",
    )
    knowledge_base_ids: Optional[List[str]] = Field(
        default=None,
        description="List of knowledge base IDs this agent can access.",
    )
    llm_provider: Optional[Literal["openai", "gemini"]] = None
    llm_model: Optional[str] = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    use_knowledge_base: bool = True
    retrieval_limit: int = Field(default=10, gt=0, le=100)
    min_similarity_score: float = Field(default=0.3, ge=0.0, le=1.0)
    max_per_document: Optional[int] = Field(default=3, ge=1)
    default_filters: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None

    def resolved_knowledge_base_ids(self) -> List[str]:
        """Combine knowledge_base_id and knowledge_base_ids without duplicates."""
        combined: List[str] = []
        if self.knowledge_base_id:
            combined.append(self.knowledge_base_id)
        if self.knowledge_base_ids:
            for kb_id in self.knowledge_base_ids:
                if kb_id and kb_id not in combined:
                    combined.append(kb_id)
        return combined


class AgentUpdate(BaseModel):
    """Payload to update an existing Agent."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    system_prompt: Optional[str] = Field(default=None, min_length=1)
    description: Optional[str] = None
    knowledge_base_id: Optional[str] = None
    knowledge_base_ids: Optional[List[str]] = None
    llm_provider: Optional[Literal["openai", "gemini"]] = None
    llm_model: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    use_knowledge_base: Optional[bool] = None
    retrieval_limit: Optional[int] = Field(default=None, gt=0, le=100)
    min_similarity_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_per_document: Optional[int] = Field(default=None, ge=1)
    default_filters: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None

    def resolved_knowledge_base_ids(self) -> Optional[List[str]]:
        """Return updated KB IDs if either knowledge_base_id or knowledge_base_ids was provided."""
        if self.knowledge_base_id is None and self.knowledge_base_ids is None:
            return None
        combined: List[str] = []
        if self.knowledge_base_id:
            combined.append(self.knowledge_base_id)
        if self.knowledge_base_ids:
            for kb_id in self.knowledge_base_ids:
                if kb_id and kb_id not in combined:
                    combined.append(kb_id)
        return combined


class AgentInfo(BaseModel):
    """Representation of a configured Agent."""

    id: str
    name: str
    description: Optional[str] = None
    system_prompt: str
    knowledge_base_ids: List[str] = Field(default_factory=list)
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    temperature: float
    max_tokens: Optional[int] = None
    use_knowledge_base: bool
    retrieval_limit: int
    min_similarity_score: float
    max_per_document: Optional[int] = None
    default_filters: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class AgentListResponse(BaseModel):
    """List of agents."""

    total: int
    agents: List[AgentInfo] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    """Summary representation of an ingested document."""

    id: str
    knowledge_base_id: str
    filename: str
    file_path: str
    content_type: Optional[str] = None
    file_size: Optional[int] = None
    content_hash: Optional[str] = None
    status: str
    error_message: Optional[str] = None
    uploaded_at: datetime
    chunk_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    deduplicated: bool = False


class DocumentListResponse(BaseModel):
    """List of documents inside a knowledge base."""

    knowledge_base_id: str
    total: int
    documents: List[DocumentInfo]


class DocumentChunk(BaseModel):
    """Representation of a retrieved document chunk."""

    chunk_id: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    similarity_score: Optional[float] = None


class SearchRequest(BaseModel):
    """Request parameters for semantic search inside a knowledge base."""

    query: str = Field(..., min_length=1)
    knowledge_base_id: Optional[str] = None
    limit: int = Field(default=10, gt=0, le=100)
    filters: Optional[Dict[str, Any]] = None
    min_score: float = Field(default=0.3, ge=0.0, le=1.0)
    max_per_document: Optional[int] = Field(default=None, ge=1)


class SearchResponse(BaseModel):
    """Response from semantic vector search."""

    knowledge_base_id: str
    query: str
    results: List[DocumentChunk]
    total_found: int


class ChatMessage(BaseModel):
    """Single message in a chat conversation."""

    role: str = Field(..., description="Sender role ('user', 'assistant', or 'system')")
    content: str = Field(..., description="Message text")


class SourceCitation(BaseModel):
    """Retrieved document chunk cited in an assistant response."""

    knowledge_base_id: Optional[str] = None
    document_id: Optional[str] = None
    document_filename: Optional[str] = None
    chunk_id: Optional[str] = None
    chunk_index: Optional[int] = None
    similarity_score: Optional[float] = None
    text_preview: str = ""


class ChatRequest(BaseModel):
    """Request model for KB-scoped chat completions."""

    messages: List[ChatMessage] = Field(..., min_length=1)
    conversation_id: Optional[str] = None
    knowledge_base_id: Optional[str] = None
    agent_id: Optional[str] = None
    use_knowledge_base: bool = True
    stream: bool = False
    limit: int = Field(default=10, gt=0, le=50)
    min_score: float = Field(default=0.3, ge=0.0, le=1.0)
    max_per_document: Optional[int] = Field(default=3, ge=1)
    filters: Optional[Dict[str, Any]] = None
    llm_provider: Optional[Literal["openai", "gemini"]] = None
    llm_model: Optional[str] = None
    max_tokens: Optional[int] = Field(default=None, gt=0)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class AgentChatRequest(BaseModel):
    """Request model for chatting with a configured Agent (unset fields inherit from Agent)."""

    messages: List[ChatMessage] = Field(..., min_length=1)
    conversation_id: Optional[str] = None
    knowledge_base_id: Optional[str] = Field(
        default=None,
        description="Optional KB ID to restrict retrieval when an agent spans multiple KBs.",
    )
    use_knowledge_base: Optional[bool] = None
    stream: bool = False
    limit: Optional[int] = Field(default=None, gt=0, le=100)
    min_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_per_document: Optional[int] = Field(default=None, ge=1)
    filters: Optional[Dict[str, Any]] = None
    llm_provider: Optional[Literal["openai", "gemini"]] = None
    llm_model: Optional[str] = None
    max_tokens: Optional[int] = Field(default=None, gt=0)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)


class ChatResponse(BaseModel):
    """Response model for chat completions."""

    message: ChatMessage
    conversation_id: str
    knowledge_base_id: Optional[str] = None
    knowledge_base_ids: List[str] = Field(default_factory=list)
    agent_id: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    sources: List[SourceCitation] = Field(default_factory=list)
    usage: Optional[Dict[str, int]] = None


class ChatStreamChunk(BaseModel):
    """Incremental chunk emitted when streaming a chat response."""

    delta: str = ""
    conversation_id: str
    knowledge_base_id: Optional[str] = None
    knowledge_base_ids: List[str] = Field(default_factory=list)
    agent_id: Optional[str] = None
    done: bool = False
    sources: Optional[List[SourceCitation]] = None
    usage: Optional[Dict[str, int]] = None


class MessageInfo(BaseModel):
    """Persisted message record."""

    id: str
    role: str
    content: str
    created_at: datetime
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ConversationSummary(BaseModel):
    """Summary entry for a conversation."""

    conversation_id: str
    knowledge_base_id: Optional[str] = None
    agent_id: Optional[str] = None
    title: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    message_count: int
    preview: str


class ConversationListResponse(BaseModel):
    """List of conversations for a knowledge base or agent."""

    knowledge_base_id: Optional[str] = None
    agent_id: Optional[str] = None
    total: int
    conversations: List[ConversationSummary]


class ConversationDetail(BaseModel):
    """Full conversation history."""

    conversation_id: str
    knowledge_base_id: Optional[str] = None
    agent_id: Optional[str] = None
    title: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    messages: List[MessageInfo]
