"""SQLAlchemy ORM models portable across SQLite, PostgreSQL, and MySQL."""

from __future__ import annotations

from datetime import datetime

from doc_intelligence.utils import utc_now

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
)
from sqlalchemy.dialects import mysql
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

# Preserve microsecond precision on MySQL/MariaDB so intra-second ordering stays deterministic
_UTC_DATETIME = DateTime().with_variant(mysql.DATETIME(fsp=6), "mysql", "mariadb")


class KnowledgeBase(Base):
    """Isolated knowledge base containing documents, vector embeddings, and chats."""

    __tablename__ = "knowledge_bases"

    id = Column(String(64), primary_key=True)
    name = Column(String(200), nullable=False, unique=True, index=True)
    description = Column(Text, nullable=True)
    system_prompt = Column(Text, nullable=True)
    embedding_provider = Column(String(32), nullable=False, default="openai")
    embedding_model = Column(
        String(128), nullable=False, default="text-embedding-3-small"
    )
    llm_provider = Column(String(32), nullable=False, default="openai")
    llm_model = Column(String(128), nullable=False, default="gpt-4o-mini")
    chunk_size = Column(Integer, nullable=False, default=2000)
    chunk_overlap = Column(Integer, nullable=False, default=200)
    min_chunk_size = Column(Integer, nullable=False, default=200)
    chunking_strategy = Column(String(32), nullable=False, default="recursive")
    meta_data = Column(JSON, nullable=True)
    created_at = Column(_UTC_DATETIME, default=utc_now, nullable=False)
    updated_at = Column(
        _UTC_DATETIME, default=utc_now, onupdate=utc_now, nullable=False
    )

    documents = relationship(
        "Document", back_populates="knowledge_base", cascade="all, delete-orphan"
    )
    conversations = relationship(
        "Conversation",
        back_populates="knowledge_base",
        cascade="all, delete-orphan",
    )
    agent_links = relationship(
        "AgentKnowledgeBase",
        back_populates="knowledge_base",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<KnowledgeBase(id={self.id}, name={self.name})>"


class Agent(Base):
    """Configurable AI agent with system prompt and knowledge base bindings."""

    __tablename__ = "agents"

    id = Column(String(64), primary_key=True)
    name = Column(String(200), nullable=False, unique=True, index=True)
    description = Column(Text, nullable=True)
    system_prompt = Column(Text, nullable=False)
    llm_provider = Column(String(32), nullable=True)
    llm_model = Column(String(128), nullable=True)
    temperature = Column(Float, nullable=False, default=0.7)
    max_tokens = Column(Integer, nullable=True)
    use_knowledge_base = Column(Boolean, nullable=False, default=True)
    retrieval_limit = Column(Integer, nullable=False, default=10)
    min_similarity_score = Column(Float, nullable=False, default=0.3)
    max_per_document = Column(Integer, nullable=True, default=3)
    default_filters = Column(JSON, nullable=True)
    meta_data = Column(JSON, nullable=True)
    created_at = Column(_UTC_DATETIME, default=utc_now, nullable=False)
    updated_at = Column(
        _UTC_DATETIME, default=utc_now, onupdate=utc_now, nullable=False
    )

    knowledge_base_links = relationship(
        "AgentKnowledgeBase",
        back_populates="agent",
        cascade="all, delete-orphan",
        order_by="AgentKnowledgeBase.created_at",
    )
    conversations = relationship("Conversation", back_populates="agent")

    @property
    def knowledge_base_ids(self) -> list[str]:
        return [link.knowledge_base_id for link in self.knowledge_base_links]

    def __repr__(self) -> str:
        return f"<Agent(id={self.id}, name={self.name})>"


class AgentKnowledgeBase(Base):
    """Many-to-many link associating Agents with KnowledgeBases."""

    __tablename__ = "agent_knowledge_bases"

    agent_id = Column(
        String(64),
        ForeignKey("agents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    knowledge_base_id = Column(
        String(64),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        primary_key=True,
        index=True,
    )
    created_at = Column(_UTC_DATETIME, default=utc_now, nullable=False)

    agent = relationship("Agent", back_populates="knowledge_base_links")
    knowledge_base = relationship("KnowledgeBase", back_populates="agent_links")

    def __repr__(self) -> str:
        return f"<AgentKnowledgeBase(agent_id={self.agent_id}, kb_id={self.knowledge_base_id})>"


class Document(Base):
    """Uploaded or ingested document belonging to a knowledge base."""

    __tablename__ = "documents"

    id = Column(String(64), primary_key=True)
    knowledge_base_id = Column(
        String(64),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    filename = Column(String(255), nullable=False, index=True)
    file_path = Column(String(1024), nullable=False)
    content_type = Column(String(128), nullable=True)
    file_size = Column(Integer, nullable=True)
    content_hash = Column(String(64), nullable=True, index=True)
    status = Column(String(32), nullable=False, default="ready")
    error_message = Column(Text, nullable=True)
    uploaded_at = Column(_UTC_DATETIME, default=utc_now, nullable=False)
    meta_data = Column(JSON, nullable=True)

    knowledge_base = relationship("KnowledgeBase", back_populates="documents")
    chunks = relationship(
        "Chunk", back_populates="document", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("idx_document_kb_hash", "knowledge_base_id", "content_hash"),
        Index("idx_document_kb_filename", "knowledge_base_id", "filename"),
    )

    def __repr__(self) -> str:
        return f"<Document(id={self.id}, kb_id={self.knowledge_base_id}, filename={self.filename})>"


class Chunk(Base):
    """Text chunk extracted from a document."""

    __tablename__ = "chunks"

    id = Column(String(64), primary_key=True)
    document_id = Column(
        String(64),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    knowledge_base_id = Column(
        String(64),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    text = Column(Text, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    meta_data = Column(JSON, nullable=True)
    created_at = Column(_UTC_DATETIME, default=utc_now, nullable=False)

    document = relationship("Document", back_populates="chunks")
    embedding = relationship(
        "Embedding", back_populates="chunk", uselist=False, cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("idx_chunk_document_index", "document_id", "chunk_index"),
        Index("idx_chunk_kb", "knowledge_base_id"),
    )

    def __repr__(self) -> str:
        return f"<Chunk(id={self.id}, document_id={self.document_id}, chunk_index={self.chunk_index})>"


class Embedding(Base):
    """Vector embedding for a chunk."""

    __tablename__ = "embeddings"

    id = Column(String(128), primary_key=True)
    chunk_id = Column(
        String(64),
        ForeignKey("chunks.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    embedding_vector = Column(LargeBinary(length=16777215), nullable=False)
    model_name = Column(String(128), nullable=False)
    created_at = Column(_UTC_DATETIME, default=utc_now, nullable=False)

    chunk = relationship("Chunk", back_populates="embedding")

    def __repr__(self) -> str:
        return f"<Embedding(id={self.id}, chunk_id={self.chunk_id}, model={self.model_name})>"


class Conversation(Base):
    """Chat conversation scoped to a knowledge base and/or agent."""

    __tablename__ = "conversations"

    id = Column(String(64), primary_key=True)
    knowledge_base_id = Column(
        String(64),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    agent_id = Column(
        String(64),
        ForeignKey("agents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    title = Column(String(255), nullable=True)
    created_at = Column(_UTC_DATETIME, default=utc_now, nullable=False)
    updated_at = Column(
        _UTC_DATETIME, default=utc_now, onupdate=utc_now, nullable=False
    )
    meta_data = Column(JSON, nullable=True)

    knowledge_base = relationship("KnowledgeBase", back_populates="conversations")
    agent = relationship("Agent", back_populates="conversations")
    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )

    def __repr__(self) -> str:
        return f"<Conversation(id={self.id}, kb_id={self.knowledge_base_id}, agent_id={self.agent_id})>"


class Message(Base):
    """Chat message within a conversation."""

    __tablename__ = "messages"

    id = Column(String(64), primary_key=True)
    conversation_id = Column(
        String(64),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role = Column(String(32), nullable=False)
    content = Column(Text, nullable=False)
    created_at = Column(_UTC_DATETIME, default=utc_now, nullable=False)
    meta_data = Column(JSON, nullable=True)

    conversation = relationship("Conversation", back_populates="messages")

    __table_args__ = (
        Index("idx_message_conversation_created", "conversation_id", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<Message(id={self.id}, conversation_id={self.conversation_id}, role={self.role})>"
