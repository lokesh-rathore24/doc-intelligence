"""Minimal tests for the RAG Pipeline using async SQLAlchemy patterns."""

import os
import uuid

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.db.models import Base
from app.db.session import _session, reset_session_context, set_session_context
from app.db.vector_store import VectorStore
from app.main import app
from app.services.chunking_service import ChunkingService
from app.services.conversation_service import ConversationService
from app.services.embedding_service import EmbeddingService
from app.services.storage_service import DocumentStorageService

# Test database setup
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"

test_engine = create_async_engine(
    TEST_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
    echo=False,
)

test_async_sessionmaker = async_sessionmaker(
    test_engine, class_=AsyncSession, expire_on_commit=False
)


@pytest_asyncio.fixture(scope="function")
async def test_db_session():
    """Create a test database session for each test."""
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with test_async_sessionmaker() as session:
        session_id = str(uuid.uuid4())
        token = set_session_context(session_id)
        _session.set(session)
        try:
            yield session
        finally:
            await session.close()
            reset_session_context(token)
            async with test_engine.begin() as conn:
                await conn.run_sync(Base.metadata.drop_all)


@pytest.fixture
def chunking_service():
    return ChunkingService(chunk_size=100, chunk_overlap=20)


@pytest.fixture
def storage_service():
    return DocumentStorageService()


@pytest.fixture
def conversation_service():
    return ConversationService()


@pytest.fixture
def embedding_service():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set")
    return EmbeddingService(api_key=api_key)


@pytest.fixture
def vector_store(embedding_service):
    return VectorStore(embedding_service)


@pytest_asyncio.fixture
async def test_client(test_db_session):
    """Create a test client for API endpoints."""
    import app.db.database as db_module
    import app.db.session as session_module

    original_sessionmaker = db_module.async_sessionmaker
    db_module.async_sessionmaker = test_async_sessionmaker

    original_set_context = session_module.set_session_context

    def test_set_session_context(session_id: str):
        session = test_async_sessionmaker()
        token = session_module._session.set(session)
        session_module._session_id_context.set(session_id)
        return token

    session_module.set_session_context = test_set_session_context

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
    finally:
        db_module.async_sessionmaker = original_sessionmaker
        session_module.set_session_context = original_set_context


# Chunking Service Tests
def test_chunk_text_basic(chunking_service):
    """Test basic text chunking."""
    text = "This is a test. This is another sentence."
    chunks = chunking_service.chunk_text(text)
    assert len(chunks) > 0
    assert all(isinstance(chunk, str) for chunk in chunks)


def test_chunk_text_empty(chunking_service):
    """Test chunking empty text."""
    chunks = chunking_service.chunk_text("")
    assert chunks == []


# Storage Service Tests
@pytest.mark.asyncio
async def test_store_document(test_db_session, storage_service):
    """Test storing a document."""
    chunks = [{"text": "Chunk 1", "metadata": {}}, {"text": "Chunk 2", "metadata": {}}]
    doc_id = await storage_service.store_document(
        filename="test.pdf", file_path="/path/test.pdf", chunks=chunks
    )
    assert doc_id is not None
    document = await storage_service.get_document(doc_id)
    assert document is not None
    assert document.filename == "test.pdf"


# Conversation Service Tests
@pytest.mark.asyncio
async def test_create_conversation(test_db_session, conversation_service):
    """Test creating a conversation."""
    conv_id = await conversation_service.create_conversation()
    assert conv_id is not None
    conversation = await conversation_service.get_conversation(conv_id)
    assert conversation is not None


@pytest.mark.asyncio
async def test_add_message(test_db_session, conversation_service):
    """Test adding messages to a conversation."""
    conv_id = await conversation_service.create_conversation()
    msg_id = await conversation_service.add_message(conv_id, "user", "Hello")
    assert msg_id is not None
    messages = await conversation_service.get_conversation_messages(conv_id)
    assert len(messages) == 1
    assert messages[0].content == "Hello"


# Vector Store Tests
@pytest.mark.asyncio
async def test_cosine_similarity(test_db_session, vector_store):
    """Test cosine similarity calculation."""
    vec1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vec2 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    similarity = vector_store._cosine_similarity(vec1, vec2)
    assert abs(similarity - 1.0) < 0.01


# API Tests
@pytest.mark.asyncio
async def test_health_endpoint(test_client):
    """Test the health check endpoint."""
    response = await test_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


@pytest.mark.asyncio
async def test_list_documents_endpoint(test_db_session, test_client, storage_service):
    """Test listing documents endpoint."""
    await storage_service.store_document(
        filename="test.pdf",
        file_path="/path/test.pdf",
        chunks=[{"text": "Test content", "metadata": {}}],
    )
    await test_db_session.commit()

    response = await test_client.get("/api/v1/documents")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 1
