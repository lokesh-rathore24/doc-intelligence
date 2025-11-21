import json
import logging
import pickle
from typing import Dict, List, Optional

import numpy as np
from sqlalchemy.orm import Session

from app.db.models import Chunk, Embedding
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


"""
# Technical Design
- Embeddings are stored as numpy arrays in the database.
- Embeddings are retrieved from the database using cosine similarity.
- Embeddings are cached in memory for fast retrieval.
- Embeddings are stored in the database (sqlite3) as BLOB (pickled numpy arrays).
"""


class VectorStore:
    """Interface for vector storage and similarity search using numpy."""

    def __init__(self, db: Session, embedding_service: EmbeddingService):
        """
        Initialize the vector store.

        Args:
            db: Database session
            embedding_service: Service for generating embeddings
        """
        self.db = db
        self.embedding_service = embedding_service
        self._embeddings_cache: Optional[Dict[str, np.ndarray]] = None
        self._cache_loaded = False

    def _load_embeddings_cache(self):
        """Load all embeddings into memory cache."""
        if self._cache_loaded:
            return

        logger.info("Loading embeddings into memory cache...")
        embeddings = self.db.query(Embedding).all()

        self._embeddings_cache = {}
        for emb in embeddings:
            try:
                # Try to deserialize as numpy array (pickle) or JSON
                if isinstance(emb.embedding_vector, bytes):
                    try:
                        vector = pickle.loads(emb.embedding_vector)
                        if isinstance(vector, np.ndarray):
                            self._embeddings_cache[emb.chunk_id] = vector
                        else:
                            self._embeddings_cache[emb.chunk_id] = np.array(
                                vector, dtype=np.float32
                            )
                    except:
                        # Try JSON deserialization
                        vector = json.loads(emb.embedding_vector.decode("utf-8"))
                        self._embeddings_cache[emb.chunk_id] = np.array(
                            vector, dtype=np.float32
                        )
                else:
                    vector = json.loads(emb.embedding_vector)
                    self._embeddings_cache[emb.chunk_id] = np.array(
                        vector, dtype=np.float32
                    )
            except Exception as e:
                logger.warning(
                    f"Failed to load embedding for chunk {emb.chunk_id}: {e}"
                )
                continue

        self._cache_loaded = True
        logger.info(f"Loaded {len(self._embeddings_cache)} embeddings into cache")

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors.

        Args:
            vec1: First vector
            vec2: Second vector

        Returns:
            Cosine similarity score (0 to 1)
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        similarity = dot_product / (norm1 * norm2)
        # Normalize to [0, 1] range (cosine similarity is [-1, 1])
        return (similarity + 1) / 2

    def search(
        self,
        query_embedding: np.ndarray,
        limit: int = 5,
        min_score: float = 0.0,
        filters: Optional[Dict] = None,
        max_per_document: Optional[int] = None,
    ) -> List[Dict]:
        """
        Search for similar chunks using cosine similarity.
        Implements document diversity to ensure results from multiple documents.

        Args:
            query_embedding: Query embedding vector
            limit: Maximum number of results to return
            min_score: Minimum similarity score threshold
            filters: Optional metadata filters (not implemented in basic version)
            max_per_document: Maximum chunks per document (None = no limit, enables diversity)

        Returns:
            List of dictionaries with chunk_id, chunk data, and similarity_score
        """
        self._load_embeddings_cache()

        if not self._embeddings_cache:
            logger.warning("No embeddings found in database")
            return []

        # Calculate similarities for all chunks
        similarities = []
        chunk_document_map = {}  # Track which document each chunk belongs to

        for chunk_id, chunk_embedding in self._embeddings_cache.items():
            similarity = self._cosine_similarity(query_embedding, chunk_embedding)
            if similarity >= min_score:
                similarities.append((chunk_id, similarity))
                # Get document_id for this chunk (we'll fetch it later if needed)

        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)

        # If max_per_document is set, implement document diversity
        if max_per_document and max_per_document > 0:
            # First, fetch document info for top candidates
            top_candidates = similarities[
                : limit * 3
            ]  # Get more candidates for diversity
            document_counts = {}  # Track how many chunks we've selected per document
            selected_results = []

            for chunk_id, score in top_candidates:
                chunk = self.db.query(Chunk).filter(Chunk.id == chunk_id).first()
                if not chunk:
                    continue

                doc_id = chunk.document_id
                current_count = document_counts.get(doc_id, 0)

                # If we haven't exceeded max_per_document for this document, add it
                if current_count < max_per_document:
                    selected_results.append((chunk_id, score, doc_id))
                    document_counts[doc_id] = current_count + 1

                    # Stop if we have enough results
                    if len(selected_results) >= limit:
                        break

            # Use selected results
            top_results = [(chunk_id, score) for chunk_id, score, _ in selected_results]
        else:
            # No diversity constraint, just take top-k
            top_results = similarities[:limit]

        # Fetch chunk data from database
        results = []
        seen_documents = set()

        for chunk_id, score in top_results:
            chunk = self.db.query(Chunk).filter(Chunk.id == chunk_id).first()
            if chunk:
                # Get document info
                document = chunk.document
                doc_filename = document.filename if document else None
                seen_documents.add(doc_filename)

                results.append(
                    {
                        "chunk_id": chunk_id,
                        "text": chunk.text,
                        "chunk_index": chunk.chunk_index,
                        "document_id": chunk.document_id,
                        "document_filename": doc_filename,
                        "similarity_score": float(score),
                        "metadata": chunk.meta_data or {},
                    }
                )

        logger.info(
            f"Retrieved {len(results)} chunks from {len(seen_documents)} documents"
        )
        return results

    def add_embedding(self, chunk_id: str, embedding: List[float], model_name: str):
        """
        Add or update an embedding for a chunk.

        Args:
            chunk_id: ID of the chunk
            embedding: Embedding vector as list of floats
            model_name: Name of the embedding model used
        """
        # Convert to numpy array and serialize
        embedding_array = np.array(embedding, dtype=np.float32)
        embedding_bytes = pickle.dumps(embedding_array)

        # Check if embedding already exists
        existing = (
            self.db.query(Embedding).filter(Embedding.chunk_id == chunk_id).first()
        )

        if existing:
            existing.embedding_vector = embedding_bytes
            existing.model_name = model_name
        else:
            new_embedding = Embedding(
                id=f"emb_{chunk_id}",
                chunk_id=chunk_id,
                embedding_vector=embedding_bytes,
                model_name=model_name,
            )
            self.db.add(new_embedding)

        # Update cache if loaded
        if self._cache_loaded:
            self._embeddings_cache[chunk_id] = embedding_array

        self.db.commit()

    def clear_cache(self):
        """Clear the embeddings cache (useful after adding new embeddings)."""
        self._embeddings_cache = None
        self._cache_loaded = False
