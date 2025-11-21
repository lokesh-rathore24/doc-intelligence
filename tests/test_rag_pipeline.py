import pytest

from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.storage_service import DocumentStorageService


def test_embedding_service():
    """Test that the embedding service can be instantiated."""
    service = EmbeddingService()
    assert service is not None


def test_chunking_service():
    """Test that the chunking service can be instantiated."""
    service = ChunkingService()
    assert service is not None


def test_storage_service():
    """Test that the storage service can be instantiated."""
    service = DocumentStorageService()
    assert service is not None


# TODO: Add comprehensive tests for your implementations
