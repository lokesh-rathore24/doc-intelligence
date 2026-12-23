"""Vector storage interface and KB-partitioned SQLAlchemy+NumPy implementation."""

from __future__ import annotations

import json
import logging
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from doc_intelligence.db.models import Chunk, Embedding

logger = logging.getLogger(__name__)


class BaseVectorStore(ABC):
    """Abstract interface allowing users to plug in custom vector databases (e.g. pgvector, Qdrant)."""

    @abstractmethod
    async def add_embeddings(
        self,
        session: AsyncSession,
        knowledge_base_id: str,
        items: Sequence[Tuple[str, str, List[float], str]],
    ) -> None:
        """Persist embeddings for `(chunk_id, document_id, vector, model_name)` items."""

    @abstractmethod
    async def search(
        self,
        session: AsyncSession,
        knowledge_base_id: str,
        query_embedding: np.ndarray,
        limit: int = 10,
        min_score: float = 0.3,
        filters: Optional[Dict[str, Any]] = None,
        max_per_document: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Search for similar chunks within a knowledge base."""

    async def delete_document(
        self, session: AsyncSession, knowledge_base_id: str, document_id: str
    ) -> None:
        """Remove vectors for a deleted document (override for external vector DBs)."""
        self.remove_document(knowledge_base_id, document_id)

    async def delete_knowledge_base(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> None:
        """Remove vectors for a deleted knowledge base (override for external vector DBs)."""
        self.invalidate_kb(knowledge_base_id)

    def remove_document(self, knowledge_base_id: str, document_id: str) -> None:
        """Optional synchronous cache invalidation hook for a document."""
        return None

    def invalidate_kb(self, knowledge_base_id: str) -> None:
        """Optional synchronous cache invalidation hook for a knowledge base."""
        return None

    def clear_cache(self) -> None:
        """Optional cache reset hook."""
        return None


def _deserialize_vector(raw_vector: Any) -> Optional[np.ndarray]:
    """Deserialize an embedding stored as pickled numpy array or JSON."""
    if isinstance(raw_vector, bytes):
        try:
            arr = pickle.loads(raw_vector)
            return np.asarray(arr, dtype=np.float32)
        except Exception:
            arr = json.loads(raw_vector.decode("utf-8"))
            return np.asarray(arr, dtype=np.float32)
    if isinstance(raw_vector, str):
        arr = json.loads(raw_vector)
        return np.asarray(arr, dtype=np.float32)
    return np.asarray(raw_vector, dtype=np.float32)


def _normalize_vector(vec: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Return L2-normalized vector and a flag indicating whether norm > 0."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr, False
    return (arr / norm).astype(np.float32), True


@dataclass
class _KBVectorCache:
    """In-memory vector cache for a single knowledge base."""

    entries: Dict[str, Tuple[str, np.ndarray, bool]] = field(default_factory=dict)
    chunk_ids: List[str] = field(default_factory=list)
    document_ids: List[str] = field(default_factory=list)
    matrix: Optional[np.ndarray] = None
    valid_mask: Optional[np.ndarray] = None
    dirty: bool = True

    def rebuild_matrix(self) -> None:
        if not self.dirty:
            return
        if not self.entries:
            self.chunk_ids = []
            self.document_ids = []
            self.matrix = None
            self.valid_mask = None
            self.dirty = False
            return

        self.chunk_ids = list(self.entries.keys())
        self.document_ids = [self.entries[cid][0] for cid in self.chunk_ids]
        vectors = [self.entries[cid][1] for cid in self.chunk_ids]
        self.valid_mask = np.array(
            [self.entries[cid][2] for cid in self.chunk_ids], dtype=bool
        )
        self.matrix = np.vstack(vectors).astype(np.float32)
        self.dirty = False


def _matches_filter_value(actual: Any, expected: Any) -> bool:
    """Match a metadata field value against a scalar or collection filter."""
    if isinstance(expected, (list, tuple, set)):
        return actual in expected
    return actual == expected


def _chunk_matches_filters(chunk: Chunk, filters: Dict[str, Any]) -> bool:
    """Check whether a Chunk ORM object satisfies metadata and document filters."""
    meta = chunk.meta_data or {}
    doc_filename = chunk.document.filename if chunk.document else None

    for key, expected in filters.items():
        if expected is None:
            continue
        if key == "document_id":
            if not _matches_filter_value(chunk.document_id, expected):
                return False
        elif key == "document_ids":
            if chunk.document_id not in expected:
                return False
        elif key in ("filename", "document_filename"):
            if not _matches_filter_value(doc_filename, expected):
                return False
        else:
            if key not in meta or not _matches_filter_value(meta.get(key), expected):
                return False
    return True


class VectorStore(BaseVectorStore):
    """Default SQLAlchemy + NumPy KB-isolated vector store."""

    def __init__(self) -> None:
        self._kb_caches: Dict[str, _KBVectorCache] = {}

    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute normalized cosine similarity in [0, 1] between two vectors."""
        arr1 = np.asarray(vec1, dtype=np.float32).reshape(-1)
        arr2 = np.asarray(vec2, dtype=np.float32).reshape(-1)
        norm1 = float(np.linalg.norm(arr1))
        norm2 = float(np.linalg.norm(arr2))
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        sim = float(np.dot(arr1, arr2) / (norm1 * norm2))
        return max(0.0, min(1.0, (sim + 1.0) / 2.0))

    async def _load_kb_cache(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> _KBVectorCache:
        """Load all embeddings for a knowledge base into memory if not cached."""
        cached = self._kb_caches.get(knowledge_base_id)
        if cached is not None:
            return cached

        stmt = (
            select(Embedding.chunk_id, Chunk.document_id, Embedding.embedding_vector)
            .join(Chunk, Embedding.chunk_id == Chunk.id)
            .filter(Chunk.knowledge_base_id == knowledge_base_id)
        )
        rows = (await session.execute(stmt)).all()

        kb_cache = _KBVectorCache()
        for chunk_id, document_id, raw_vector in rows:
            try:
                vec = _deserialize_vector(raw_vector)
                if vec is None or vec.size == 0:
                    continue
                unit_vec, is_valid = _normalize_vector(vec)
                kb_cache.entries[chunk_id] = (document_id, unit_vec, is_valid)
            except Exception as exc:
                logger.warning(
                    "Failed to deserialize embedding for chunk %s: %s", chunk_id, exc
                )
        kb_cache.dirty = True
        kb_cache.rebuild_matrix()
        self._kb_caches[knowledge_base_id] = kb_cache
        logger.info(
            "Loaded %d embedding(s) into vector cache for kb=%s",
            len(kb_cache.entries),
            knowledge_base_id,
        )
        return kb_cache

    async def add_embeddings(
        self,
        session: AsyncSession,
        knowledge_base_id: str,
        items: Sequence[Tuple[str, str, List[float], str]],
    ) -> None:
        """
        Persist embeddings in bulk and update the in-memory KB cache.

        Each item is (chunk_id, document_id, embedding_vector, model_name).
        """
        if not items:
            return

        chunk_ids = [item[0] for item in items]
        existing_stmt = select(Embedding).filter(Embedding.chunk_id.in_(chunk_ids))
        existing_rows = (await session.execute(existing_stmt)).scalars().all()
        existing_map = {row.chunk_id: row for row in existing_rows}

        kb_cache = self._kb_caches.get(knowledge_base_id)

        for chunk_id, document_id, vector_list, model_name in items:
            arr = np.asarray(vector_list, dtype=np.float32)
            emb_bytes = pickle.dumps(arr)
            existing = existing_map.get(chunk_id)
            if existing is not None:
                existing.embedding_vector = emb_bytes
                existing.model_name = model_name
            else:
                session.add(
                    Embedding(
                        id=f"emb_{chunk_id}",
                        chunk_id=chunk_id,
                        embedding_vector=emb_bytes,
                        model_name=model_name,
                    )
                )

            if kb_cache is not None:
                unit_vec, is_valid = _normalize_vector(arr)
                kb_cache.entries[chunk_id] = (document_id, unit_vec, is_valid)
                kb_cache.dirty = True

        await session.flush()
        logger.debug(
            "Stored %d embedding(s) for kb=%s", len(items), knowledge_base_id
        )

    def remove_document(self, knowledge_base_id: str, document_id: str) -> None:
        """Remove a document's vectors from the in-memory KB cache."""
        kb_cache = self._kb_caches.get(knowledge_base_id)
        if kb_cache is None:
            return
        to_delete = [
            cid for cid, (doc_id, _, _) in kb_cache.entries.items() if doc_id == document_id
        ]
        if to_delete:
            for cid in to_delete:
                kb_cache.entries.pop(cid, None)
            kb_cache.dirty = True
            logger.debug(
                "Evicted %d vector(s) for doc=%s from cache kb=%s",
                len(to_delete),
                document_id,
                knowledge_base_id,
            )

    def invalidate_kb(self, knowledge_base_id: str) -> None:
        """Drop a knowledge base from the in-memory cache."""
        if self._kb_caches.pop(knowledge_base_id, None) is not None:
            logger.debug("Invalidated vector cache for kb=%s", knowledge_base_id)

    def clear_cache(self) -> None:
        """Clear all cached knowledge base indices."""
        if self._kb_caches:
            logger.debug("Cleared vector cache (%d KB entries)", len(self._kb_caches))
        self._kb_caches.clear()

    async def search(
        self,
        session: AsyncSession,
        knowledge_base_id: str,
        query_embedding: np.ndarray,
        limit: int = 10,
        min_score: float = 0.3,
        filters: Optional[Dict[str, Any]] = None,
        max_per_document: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks inside a specific knowledge base.

        Supports metadata/document filters and per-document result diversity.
        """
        kb_cache = await self._load_kb_cache(session, knowledge_base_id)
        kb_cache.rebuild_matrix()

        if kb_cache.matrix is None or not kb_cache.chunk_ids:
            return []

        q_norm, q_valid = _normalize_vector(query_embedding)
        if not q_valid:
            return []

        if kb_cache.matrix.shape[1] != q_norm.shape[0]:
            raise ValueError(
                f"Query embedding dimension ({q_norm.shape[0]}) does not match "
                f"indexed dimension ({kb_cache.matrix.shape[1]})"
            )

        raw_sims = np.einsum("ij,j->i", kb_cache.matrix, q_norm)
        scores = np.clip((raw_sims + 1.0) / 2.0, 0.0, 1.0)
        if kb_cache.valid_mask is not None:
            scores = np.where(kb_cache.valid_mask, scores, 0.0)

        allowed_doc_ids: Optional[Iterable[str]] = None
        if filters:
            if filters.get("document_id") is not None:
                val = filters["document_id"]
                allowed_doc_ids = set(val) if isinstance(val, (list, tuple, set)) else {val}
            elif filters.get("document_ids") is not None:
                allowed_doc_ids = set(filters["document_ids"])

        if allowed_doc_ids is not None:
            doc_mask = np.array(
                [doc_id in allowed_doc_ids for doc_id in kb_cache.document_ids],
                dtype=bool,
            )
            eligible_indices = np.where((scores >= min_score) & doc_mask)[0]
        else:
            eligible_indices = np.where(scores >= min_score)[0]

        if eligible_indices.size == 0:
            return []

        sorted_order = eligible_indices[np.argsort(scores[eligible_indices])[::-1]]

        results: List[Dict[str, Any]] = []
        document_counts: Dict[str, int] = {}
        batch_size = max(limit * 4, 50)

        for offset in range(0, len(sorted_order), batch_size):
            batch_idx = sorted_order[offset : offset + batch_size]
            batch_pairs = [
                (kb_cache.chunk_ids[int(i)], float(scores[int(i)])) for i in batch_idx
            ]
            batch_chunk_ids = [cid for cid, _ in batch_pairs]

            stmt = (
                select(Chunk)
                .options(selectinload(Chunk.document))
                .filter(Chunk.id.in_(batch_chunk_ids))
            )
            chunks = (await session.execute(stmt)).scalars().all()
            chunk_map = {chunk.id: chunk for chunk in chunks}

            for cid, score in batch_pairs:
                chunk = chunk_map.get(cid)
                if chunk is None:
                    continue
                if filters and not _chunk_matches_filters(chunk, filters):
                    continue

                doc_id = chunk.document_id
                if max_per_document and max_per_document > 0:
                    count = document_counts.get(doc_id, 0)
                    if count >= max_per_document:
                        continue
                    document_counts[doc_id] = count + 1

                results.append(
                    {
                        "chunk_id": cid,
                        "text": chunk.text,
                        "chunk_index": chunk.chunk_index,
                        "document_id": doc_id,
                        "knowledge_base_id": chunk.knowledge_base_id,
                        "document_filename": (
                            chunk.document.filename if chunk.document else None
                        ),
                        "similarity_score": score,
                        "metadata": chunk.meta_data or {},
                    }
                )
                if len(results) >= limit:
                    logger.debug(
                        "Vector search kb=%s matched %d candidate(s), returning %d",
                        knowledge_base_id,
                        int(eligible_indices.size),
                        len(results),
                    )
                    return results

        logger.debug(
            "Vector search kb=%s matched %d candidate(s), returning %d",
            knowledge_base_id,
            int(eligible_indices.size),
            len(results),
        )
        return results


SQLAlchemyVectorStore = VectorStore
