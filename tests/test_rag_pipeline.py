import pytest
import os
import tempfile
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
import numpy as np

from app.db.database import init_db
from app.db.models import Base, Document, Chunk, Conversation, Message, Embedding
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.storage_service import DocumentStorageService
from app.db.vector_store import VectorStore
from app.services.rag_service import RAGService


# Test fixtures
@pytest.fixture
def test_db():
    """Create a temporary test database."""
    # Create in-memory SQLite database for testing
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def chunking_service():
    """Create a chunking service instance."""
    return ChunkingService(chunk_size=100, chunk_overlap=20)


@pytest.fixture
def storage_service(test_db):
    """Create a storage service instance with test database."""
    return DocumentStorageService(test_db)


@pytest.fixture
def embedding_service():
    """Create an embedding service instance (requires OPENAI_API_KEY)."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set, skipping embedding tests")
    return EmbeddingService(api_key=api_key)


@pytest.fixture
def vector_store(test_db, embedding_service):
    """Create a vector store instance."""
    return VectorStore(test_db, embedding_service)


# Chunking Service Tests
def test_chunking_service_initialization():
    """Test that the chunking service can be instantiated."""
    service = ChunkingService()
    assert service is not None
    assert service.chunk_size == 1000
    assert service.chunk_overlap == 200


def test_chunking_service_custom_params():
    """Test chunking service with custom parameters."""
    service = ChunkingService(chunk_size=500, chunk_overlap=50)
    assert service.chunk_size == 500
    assert service.chunk_overlap == 50


def test_chunking_service_invalid_params():
    """Test chunking service with invalid parameters."""
    with pytest.raises(ValueError):
        ChunkingService(chunk_size=0)
    
    with pytest.raises(ValueError):
        ChunkingService(chunk_overlap=-1)
    
    with pytest.raises(ValueError):
        ChunkingService(chunk_size=100, chunk_overlap=150)


def test_chunk_text_basic(chunking_service):
    """Test basic text chunking."""
    text = "This is a test. This is another sentence. And one more."
    chunks = chunking_service.chunk_text(text)
    assert len(chunks) > 0
    assert all(isinstance(chunk, str) for chunk in chunks)


def test_chunk_text_empty(chunking_service):
    """Test chunking empty text."""
    chunks = chunking_service.chunk_text("")
    assert chunks == []


def test_chunk_text_large(chunking_service):
    """Test chunking large text."""
    # Create text larger than chunk size
    text = ". ".join([f"Sentence {i}" for i in range(100)])
    chunks = chunking_service.chunk_text(text)
    assert len(chunks) > 1
    # Verify chunks don't exceed size (with some tolerance)
    for chunk in chunks:
        assert len(chunk) <= chunking_service.chunk_size + 100  # Allow some tolerance


def test_chunk_document(chunking_service):
    """Test chunking document with metadata."""
    text = "First sentence. Second sentence. Third sentence."
    metadata = {"source": "test.pdf"}
    chunks = chunking_service.chunk_document(text, metadata)
    
    assert len(chunks) > 0
    for idx, chunk_data in enumerate(chunks):
        assert "text" in chunk_data
        assert "metadata" in chunk_data
        assert chunk_data["metadata"]["chunk_index"] == idx
        assert chunk_data["metadata"]["source"] == "test.pdf"


# Storage Service Tests
def test_storage_service_initialization(test_db):
    """Test that the storage service can be instantiated."""
    service = DocumentStorageService(test_db)
    assert service is not None


def test_store_document(storage_service):
    """Test storing a document."""
    chunks = [
        {"text": "Chunk 1 text", "metadata": {}},
        {"text": "Chunk 2 text", "metadata": {}}
    ]
    doc_id = storage_service.store_document(
        filename="test.pdf",
        file_path="/path/to/test.pdf",
        chunks=chunks
    )
    
    assert doc_id is not None
    document = storage_service.get_document(doc_id)
    assert document is not None
    assert document.filename == "test.pdf"


def test_get_chunks_by_document(storage_service):
    """Test retrieving chunks for a document."""
    chunks = [
        {"text": "Chunk 1", "metadata": {}},
        {"text": "Chunk 2", "metadata": {}},
        {"text": "Chunk 3", "metadata": {}}
    ]
    doc_id = storage_service.store_document(
        filename="test.pdf",
        file_path="/path/to/test.pdf",
        chunks=chunks
    )
    
    retrieved_chunks = storage_service.get_chunks_by_document(doc_id)
    assert len(retrieved_chunks) == 3
    assert retrieved_chunks[0].chunk_index == 0
    assert retrieved_chunks[1].chunk_index == 1


def test_create_conversation(storage_service):
    """Test creating a conversation."""
    conv_id = storage_service.create_conversation()
    assert conv_id is not None
    
    conversation = storage_service.get_conversation(conv_id)
    assert conversation is not None


def test_add_message(storage_service):
    """Test adding messages to a conversation."""
    conv_id = storage_service.create_conversation()
    msg_id = storage_service.add_message(conv_id, "user", "Hello")
    
    assert msg_id is not None
    messages = storage_service.get_conversation_messages(conv_id)
    assert len(messages) == 1
    assert messages[0].role == "user"
    assert messages[0].content == "Hello"


def test_get_conversation_messages(storage_service):
    """Test retrieving conversation messages."""
    conv_id = storage_service.create_conversation()
    storage_service.add_message(conv_id, "user", "Message 1")
    storage_service.add_message(conv_id, "assistant", "Response 1")
    storage_service.add_message(conv_id, "user", "Message 2")
    
    messages = storage_service.get_conversation_messages(conv_id)
    assert len(messages) == 3
    assert messages[0].content == "Message 1"
    assert messages[1].content == "Response 1"


def test_document_exists(storage_service):
    """Test checking if document exists."""
    assert storage_service.document_exists("nonexistent.pdf") == False
    
    storage_service.store_document(
        filename="test.pdf",
        file_path="/path/to/test.pdf",
        chunks=[{"text": "Test", "metadata": {}}]
    )
    
    assert storage_service.document_exists("test.pdf") == True


# Vector Store Tests
def test_vector_store_initialization(test_db, embedding_service):
    """Test vector store initialization."""
    vector_store = VectorStore(test_db, embedding_service)
    assert vector_store is not None


def test_cosine_similarity(test_db, embedding_service):
    """Test cosine similarity calculation."""
    vector_store = VectorStore(test_db, embedding_service)
    
    vec1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vec2 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    similarity = vector_store._cosine_similarity(vec1, vec2)
    assert abs(similarity - 1.0) < 0.01  # Should be very similar
    
    vec3 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    similarity = vector_store._cosine_similarity(vec1, vec3)
    assert similarity < 1.0  # Should be less similar


def test_add_embedding(test_db, embedding_service):
    """Test adding embeddings to vector store."""
    vector_store = VectorStore(test_db, embedding_service)
    
    # Create a chunk first
    storage_service = DocumentStorageService(test_db)
    chunks = [{"text": "Test chunk", "metadata": {}}]
    doc_id = storage_service.store_document("test.pdf", "/path/test.pdf", chunks)
    chunk = storage_service.get_chunks_by_document(doc_id)[0]
    
    # Add embedding
    embedding = [0.1, 0.2, 0.3] * 512  # Mock embedding vector
    vector_store.add_embedding(chunk.id, embedding, "test-model")
    
    # Verify embedding was stored
    emb = test_db.query(Embedding).filter(Embedding.chunk_id == chunk.id).first()
    assert emb is not None
    assert emb.model_name == "test-model"


# Integration Tests (require OpenAI API key)
@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
def test_embedding_service_generation(embedding_service):
    """Test embedding generation (requires API key)."""
    text = "This is a test sentence."
    embedding = embedding_service.generate_embedding(text)
    
    assert embedding is not None
    assert isinstance(embedding, list)
    assert len(embedding) > 0
    assert all(isinstance(x, float) for x in embedding)


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
def test_embedding_service_batch(embedding_service):
    """Test batch embedding generation."""
    texts = ["First text", "Second text", "Third text"]
    embeddings = embedding_service.generate_embeddings_batch(texts)
    
    assert len(embeddings) == len(texts)
    assert all(len(emb) > 0 for emb in embeddings)


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
def test_vector_search_integration(test_db, embedding_service):
    """Test vector search with real embeddings."""
    # Setup
    storage_service = DocumentStorageService(test_db)
    vector_store = VectorStore(test_db, embedding_service)
    
    # Create document with chunks
    chunks_data = [
        {"text": "Python is a programming language", "metadata": {}},
        {"text": "FastAPI is a web framework", "metadata": {}},
        {"text": "SQLite is a database", "metadata": {}}
    ]
    doc_id = storage_service.store_document("test.pdf", "/path/test.pdf", chunks_data)
    
    # Generate and store embeddings
    chunk_objects = storage_service.get_chunks_by_document(doc_id)
    for chunk_obj, chunk_data in zip(chunk_objects, chunks_data):
        embedding = embedding_service.generate_embedding(chunk_data["text"])
        vector_store.add_embedding(chunk_obj.id, embedding, embedding_service.model)
    
    # Search
    query = "What is Python?"
    query_embedding = embedding_service.generate_embedding(query)
    query_embedding_array = np.array(query_embedding, dtype=np.float32)
    
    results = vector_store.search(query_embedding_array, limit=2)
    
    assert len(results) > 0
    assert results[0]["similarity_score"] > 0  # Should have some similarity
    assert "text" in results[0]
    assert "chunk_id" in results[0]


# Error Handling Tests
def test_embedding_service_empty_text(embedding_service):
    """Test embedding service with empty text."""
    with pytest.raises(ValueError):
        embedding_service.generate_embedding("")


def test_chunking_service_edge_cases(chunking_service):
    """Test chunking service with edge cases."""
    # Very short text
    chunks = chunking_service.chunk_text("Short.")
    assert len(chunks) >= 1
    
    # Text with only whitespace
    chunks = chunking_service.chunk_text("   \n\n   ")
    assert len(chunks) == 0


def test_storage_service_nonexistent_document(storage_service):
    """Test retrieving nonexistent document."""
    doc = storage_service.get_document("nonexistent-id")
    assert doc is None


def test_storage_service_nonexistent_conversation(storage_service):
    """Test retrieving nonexistent conversation."""
    conv = storage_service.get_conversation("nonexistent-id")
    assert conv is None
