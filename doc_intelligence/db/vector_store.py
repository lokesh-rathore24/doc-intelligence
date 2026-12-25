"""Vector storage interface and KB-partitioned SQLAlchemy+NumPy implementation."""

from __future__ import annotations

import asyncio
import json
import logging
import pickle
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.db.models import Chunk, Document, Embedding
from doc_intelligence.exceptions import ValidationError
from doc_intelligence.utils import chunk_matches_filters, matches_metadata_filter, utc_now

logger = logging.getLogger(__name__)

_COMPACT_THRESHOLD = 512
_VEC_MAGIC = b"VEC1"
_UPSERT_BATCH = 500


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

    async def close(self) -> None:
        """Optional async resource cleanup hook for external vector backends."""
        return None


def _serialize_vector(arr: np.ndarray) -> bytes:
    """Serialize a vector cleanly as header-prefixed little-endian float32 bytes."""
    vec = np.asarray(arr, dtype="<f4").reshape(-1)
    return _VEC_MAGIC + vec.tobytes()


def _parse_json_vector(raw_text: str) -> np.ndarray:
    loaded = json.loads(raw_text)
    if not isinstance(loaded, list):
        raise ValidationError("JSON embedding must be a 1D numeric list")
    arr = np.asarray(loaded, dtype=np.float32)
    if arr.ndim != 1:
        raise ValidationError("Embedding array must be 1-dimensional")
    return arr


def _looks_like_legacy_pickle(raw_bytes: bytes) -> bool:
    if not raw_bytes:
        return False
    if raw_bytes[:1] == b"\x80":
        return True
    if raw_bytes[:1] in (b"(", b"]", b"}", b"c", b"\x89", b"I", b"F", b"N", b"V"):
        return True
    return False


def _deserialize_vector(
    raw_vector: Any, *, allow_legacy_pickle: bool = False
) -> Optional[np.ndarray]:
    """Deserialize an embedding stored as VEC1 float32 bytes, JSON, or opt-in legacy pickle."""
    if isinstance(raw_vector, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw_vector)
        if raw_bytes.startswith(_VEC_MAGIC):
            payload = raw_bytes[len(_VEC_MAGIC) :]
            if not payload:
                return np.empty(0, dtype=np.float32)
            if len(payload) % 4 != 0:
                raise ValidationError("Corrupted VEC1 binary embedding length")
            return np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True)

        if raw_bytes[:1] in (b"[", b" ", b"\t", b"\n"):
            try:
                return _parse_json_vector(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if not allow_legacy_pickle:
                    raise ValidationError(f"Invalid JSON embedding: {exc}") from exc

        if _looks_like_legacy_pickle(raw_bytes):
            if not allow_legacy_pickle:
                raise ValidationError(
                    "Legacy pickled embedding encountered. Set allow_legacy_pickle_vectors=True "
                    "or run migrate_legacy_vectors() to convert stored embeddings safely."
                )
            arr = pickle.loads(raw_bytes)  # noqa: S301 - opt-in legacy migration only
            vec = np.asarray(arr, dtype=np.float32)
            if vec.ndim != 1:
                raise ValidationError("Unpickled embedding must be 1-dimensional")
            return vec

        if allow_legacy_pickle:
            try:
                arr = pickle.loads(raw_bytes)  # noqa: S301 - opt-in legacy migration only
                vec = np.asarray(arr, dtype=np.float32)
                if vec.ndim == 1:
                    return vec
            except Exception:
                pass

        raise ValidationError("Unrecognized binary embedding format")

    if isinstance(raw_vector, str):
        return _parse_json_vector(raw_vector)

    vec = np.asarray(raw_vector, dtype=np.float32)
    if vec.ndim != 1:
        raise ValidationError("Embedding array must be 1-dimensional")
    return vec


def _normalize_vector(vec: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Return L2-normalized vector and a flag indicating whether values are finite and norm > 0."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return arr, False
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm == 0.0:
        return arr, False
    return (arr / norm).astype(np.float32, copy=False), True


@dataclass
class _KBVectorCache:
    """Memory-compact vector matrix cache for a single knowledge base."""

    chunk_ids: List[str] = field(default_factory=list)
    document_ids: List[str] = field(default_factory=list)
    index_by_chunk_id: Dict[str, int] = field(default_factory=dict)
    matrix: Optional[np.ndarray] = None
    valid_mask: Optional[np.ndarray] = None
    expected_dim: Optional[int] = None
    fingerprint: Optional[Tuple[int, Optional[datetime]]] = None
    dirty: bool = False
    _pending: Dict[str, Tuple[str, np.ndarray, bool]] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunk_ids) + len(self._pending)

    def _validate_dim(self, dim: int) -> None:
        if self.expected_dim is None:
            self.expected_dim = dim
        elif self.expected_dim != dim:
            raise ValidationError(
                f"Inconsistent embedding dimension in knowledge base: "
                f"expected {self.expected_dim}, got {dim}"
            )

    def add_or_update(
        self, chunk_id: str, document_id: str, unit_vec: np.ndarray, is_valid: bool
    ) -> None:
        self._validate_dim(int(unit_vec.shape[0]))
        existing_idx = self.index_by_chunk_id.get(chunk_id)
        if (
            existing_idx is not None
            and self.matrix is not None
            and self.valid_mask is not None
            and unit_vec.shape[0] == self.matrix.shape[1]
        ):
            self.matrix[existing_idx] = unit_vec
            self.valid_mask[existing_idx] = is_valid
            self.document_ids[existing_idx] = document_id
            return

        if existing_idx is not None:
            self._remove_chunk_ids({chunk_id})

        self._pending[chunk_id] = (document_id, unit_vec, is_valid)
        if len(self._pending) >= _COMPACT_THRESHOLD:
            self.rebuild_matrix()

    def _slice_keep_indices(self, keep_indices: List[int]) -> None:
        if not keep_indices:
            self.chunk_ids = []
            self.document_ids = []
            self.index_by_chunk_id = {}
            self.matrix = None
            self.valid_mask = None
            if not self._pending:
                self.expected_dim = None
            return

        idx_arr = np.asarray(keep_indices, dtype=np.intp)
        if self.matrix is not None:
            self.matrix = np.ascontiguousarray(self.matrix[idx_arr])
        if self.valid_mask is not None:
            self.valid_mask = np.ascontiguousarray(self.valid_mask[idx_arr])
        self.chunk_ids = [self.chunk_ids[i] for i in keep_indices]
        self.document_ids = [self.document_ids[i] for i in keep_indices]
        self.index_by_chunk_id = {cid: i for i, cid in enumerate(self.chunk_ids)}

    def _remove_chunk_ids(self, target_ids: Set[str]) -> int:
        removed = 0
        for cid in target_ids:
            if self._pending.pop(cid, None) is not None:
                removed += 1
        if self.matrix is None or not self.chunk_ids:
            if not self._pending and self.matrix is None:
                self.expected_dim = None
            return removed

        keep_indices = [
            i for i, cid in enumerate(self.chunk_ids) if cid not in target_ids
        ]
        if len(keep_indices) < len(self.chunk_ids):
            removed += len(self.chunk_ids) - len(keep_indices)
            self._slice_keep_indices(keep_indices)
        return removed

    def remove_document(self, document_id: str) -> int:
        removed = 0
        pending_del = [
            cid for cid, (did, _, _) in self._pending.items() if did == document_id
        ]
        for cid in pending_del:
            self._pending.pop(cid, None)
            removed += 1

        if self.matrix is None or not self.document_ids:
            if not self._pending and self.matrix is None:
                self.expected_dim = None
            return removed

        keep_indices = [
            i for i, did in enumerate(self.document_ids) if did != document_id
        ]
        if len(keep_indices) < len(self.document_ids):
            removed += len(self.document_ids) - len(keep_indices)
            self._slice_keep_indices(keep_indices)
        return removed

    def rebuild_matrix(self) -> None:
        if not self._pending:
            return

        new_cids = list(self._pending.keys())
        new_dids = [self._pending[cid][0] for cid in new_cids]
        new_vecs = [self._pending[cid][1] for cid in new_cids]
        new_valid = np.array([self._pending[cid][2] for cid in new_cids], dtype=bool)
        new_matrix = np.vstack(new_vecs).astype(np.float32, copy=False)

        if self.matrix is None or not self.chunk_ids:
            self.chunk_ids = new_cids
            self.document_ids = new_dids
            self.matrix = new_matrix
            self.valid_mask = new_valid
            self.index_by_chunk_id = {cid: i for i, cid in enumerate(self.chunk_ids)}
        else:
            offset = len(self.chunk_ids)
            self.chunk_ids.extend(new_cids)
            self.document_ids.extend(new_dids)
            self.matrix = np.vstack((self.matrix, new_matrix)).astype(
                np.float32, copy=False
            )
            self.valid_mask = (
                np.concatenate((self.valid_mask, new_valid))
                if self.valid_mask is not None
                else new_valid
            )
            for idx, cid in enumerate(new_cids):
                self.index_by_chunk_id[cid] = offset + idx

        # Drop per-entry tuples and 1D vectors once stacked into contiguous matrix
        self._pending.clear()


_matches_filter_value = matches_metadata_filter
_chunk_matches_filters = chunk_matches_filters


class VectorStore(BaseVectorStore):
    """Default SQLAlchemy + NumPy KB-isolated vector store with bounded LRU caching."""

    def __init__(
        self,
        *,
        max_cached_kbs: Optional[int] = 64,
        allow_legacy_pickle: bool = False,
    ) -> None:
        if max_cached_kbs is not None and max_cached_kbs < 1:
            raise ValueError("max_cached_kbs must be >= 1 or None")
        self.max_cached_kbs = max_cached_kbs
        self.allow_legacy_pickle = allow_legacy_pickle
        self._kb_caches: OrderedDict[str, _KBVectorCache] = OrderedDict()
        self._kb_locks: Dict[str, asyncio.Lock] = {}

    def _get_kb_lock(self, knowledge_base_id: str) -> asyncio.Lock:
        lock = self._kb_locks.get(knowledge_base_id)
        if lock is None:
            lock = asyncio.Lock()
            self._kb_locks[knowledge_base_id] = lock
        return lock

    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute non-negative cosine similarity in [0, 1] between two vectors."""
        arr1 = np.asarray(vec1, dtype=np.float32).reshape(-1)
        arr2 = np.asarray(vec2, dtype=np.float32).reshape(-1)
        norm1 = float(np.linalg.norm(arr1))
        norm2 = float(np.linalg.norm(arr2))
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        sim = float(np.dot(arr1, arr2) / (norm1 * norm2))
        return max(0.0, min(1.0, sim))

    def _prune_unlocked_locks(self, exclude_kb: Optional[str] = None) -> None:
        stale = [
            kb_id
            for kb_id, lk in self._kb_locks.items()
            if kb_id != exclude_kb and kb_id not in self._kb_caches and not lk.locked()
        ]
        for kb_id in stale:
            self._kb_locks.pop(kb_id, None)

    def _register_rollback_invalidation(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> None:
        info_key = "_doc_intel_vec_rollback_kbs"
        registered: Optional[Set[str]] = session.info.get(info_key)
        if registered is None:
            registered = set()
            session.info[info_key] = registered
            sync_sess = getattr(session, "sync_session", None)
            if sync_sess is not None:

                def _on_rollback(_sess) -> None:
                    for kb_id in list(registered):
                        self.invalidate_kb(kb_id)

                event.listen(sync_sess, "after_rollback", _on_rollback, once=True)
        registered.add(knowledge_base_id)

    async def _get_kb_fingerprint(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> Tuple[int, Optional[datetime]]:
        stmt = (
            select(func.count(Embedding.id), func.max(Embedding.created_at))
            .join(Chunk, Embedding.chunk_id == Chunk.id)
            .filter(Chunk.knowledge_base_id == knowledge_base_id)
        )
        row = (await session.execute(stmt)).one()
        return int(row[0] or 0), row[1]

    async def _load_kb_cache_unlocked(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> _KBVectorCache:
        """Stream embeddings for a KB into cache while caller holds _get_kb_lock."""
        fp = await self._get_kb_fingerprint(session, knowledge_base_id)
        cached = self._kb_caches.get(knowledge_base_id)
        if (
            cached is not None
            and not cached.dirty
            and cached.fingerprint == fp
        ):
            self._kb_caches.move_to_end(knowledge_base_id)
            return cached

        stmt = (
            select(
                Embedding.chunk_id, Chunk.document_id, Embedding.embedding_vector
            )
            .join(Chunk, Embedding.chunk_id == Chunk.id)
            .filter(Chunk.knowledge_base_id == knowledge_base_id)
            .execution_options(yield_per=1000)
        )
        result_stream = await session.stream(stmt)

        kb_cache = _KBVectorCache()
        async for chunk_id, document_id, raw_vector in result_stream:
            try:
                vec = _deserialize_vector(
                    raw_vector, allow_legacy_pickle=self.allow_legacy_pickle
                )
                if vec is None or vec.size == 0:
                    continue
                unit_vec, is_valid = _normalize_vector(vec)
                kb_cache.add_or_update(chunk_id, document_id, unit_vec, is_valid)
            except ValidationError:
                raise
            except Exception as exc:
                logger.warning(
                    "Failed to deserialize embedding for chunk %s: %s",
                    chunk_id,
                    exc,
                )
        kb_cache.rebuild_matrix()
        kb_cache.fingerprint = fp

        self._kb_caches[knowledge_base_id] = kb_cache
        self._kb_caches.move_to_end(knowledge_base_id)
        if self.max_cached_kbs is not None:
            while len(self._kb_caches) > self.max_cached_kbs:
                evicted_kb, _ = self._kb_caches.popitem(last=False)
                evicted_lock = self._kb_locks.get(evicted_kb)
                if evicted_lock is not None and not evicted_lock.locked():
                    self._kb_locks.pop(evicted_kb, None)
                logger.debug("Evicted LRU vector cache for kb=%s", evicted_kb)
        self._prune_unlocked_locks(exclude_kb=knowledge_base_id)

        logger.info(
            "Loaded %d embedding(s) into vector cache for kb=%s",
            len(kb_cache),
            knowledge_base_id,
        )
        return kb_cache

    async def _load_kb_cache(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> _KBVectorCache:
        """Stream embeddings for a KB into a compact contiguous matrix cache."""
        async with self._get_kb_lock(knowledge_base_id):
            return await self._load_kb_cache_unlocked(session, knowledge_base_id)

    async def add_embeddings(
        self,
        session: AsyncSession,
        knowledge_base_id: str,
        items: Sequence[Tuple[str, str, List[float], str]],
    ) -> None:
        """
        Persist embeddings in bulk and update the in-memory KB cache if loaded.

        Each item is (chunk_id, document_id, embedding_vector, model_name).
        """
        if not items:
            return

        chunk_ids = [item[0] for item in items]
        existing_map: Dict[str, Embedding] = {}
        for start in range(0, len(chunk_ids), _UPSERT_BATCH):
            batch_ids = chunk_ids[start : start + _UPSERT_BATCH]
            existing_stmt = select(Embedding).filter(Embedding.chunk_id.in_(batch_ids))
            existing_rows = (await session.execute(existing_stmt)).scalars().all()
            for row in existing_rows:
                existing_map[row.chunk_id] = row

        async with self._get_kb_lock(knowledge_base_id):
            kb_cache = self._kb_caches.get(knowledge_base_id)
            if kb_cache is not None:
                self._kb_caches.move_to_end(knowledge_base_id)

            new_rows: List[Embedding] = []
            now = utc_now()
            for chunk_id, document_id, vector_list, model_name in items:
                arr = np.asarray(vector_list, dtype=np.float32)
                emb_bytes = _serialize_vector(arr)
                existing = existing_map.get(chunk_id)
                if existing is not None:
                    existing.embedding_vector = emb_bytes
                    existing.model_name = model_name
                    existing.created_at = now
                else:
                    new_rows.append(
                        Embedding(
                            id=f"emb_{chunk_id}"[:128],
                            chunk_id=chunk_id,
                            embedding_vector=emb_bytes,
                            model_name=model_name,
                            created_at=now,
                        )
                    )

                if kb_cache is not None:
                    unit_vec, is_valid = _normalize_vector(arr)
                    kb_cache.add_or_update(chunk_id, document_id, unit_vec, is_valid)

            if new_rows:
                session.add_all(new_rows)
            await session.flush()

            self._register_rollback_invalidation(session, knowledge_base_id)
            if kb_cache is not None:
                kb_cache.fingerprint = await self._get_kb_fingerprint(
                    session, knowledge_base_id
                )
                kb_cache.dirty = False

        logger.debug(
            "Stored %d embedding(s) for kb=%s", len(items), knowledge_base_id
        )

    async def migrate_legacy_vectors(
        self,
        session: AsyncSession,
        knowledge_base_id: Optional[str] = None,
    ) -> int:
        """Convert legacy pickled/JSON embeddings into safe VEC1 float32 format."""
        converted = 0
        last_id: Optional[str] = None
        while True:
            stmt = select(Embedding).order_by(Embedding.id.asc()).limit(_UPSERT_BATCH)
            if knowledge_base_id is not None:
                stmt = stmt.join(Chunk, Embedding.chunk_id == Chunk.id).filter(
                    Chunk.knowledge_base_id == knowledge_base_id
                )
            if last_id is not None:
                stmt = stmt.filter(Embedding.id > last_id)

            rows = (await session.execute(stmt)).scalars().all()
            if not rows:
                break
            last_id = rows[-1].id

            batch_converted = 0
            for row in rows:
                raw = row.embedding_vector
                if isinstance(raw, (bytes, bytearray, memoryview)):
                    mv = memoryview(raw)
                    if (
                        len(mv) >= len(_VEC_MAGIC)
                        and bytes(mv[: len(_VEC_MAGIC)]) == _VEC_MAGIC
                    ):
                        continue
                vec = _deserialize_vector(raw, allow_legacy_pickle=True)
                if vec is None:
                    continue
                row.embedding_vector = _serialize_vector(vec)
                row.created_at = utc_now()
                batch_converted += 1

            if batch_converted:
                converted += batch_converted
                await session.flush()

        if converted:
            if knowledge_base_id is not None:
                self.invalidate_kb(knowledge_base_id)
            else:
                self.clear_cache()
        return converted

    async def delete_document(
        self, session: AsyncSession, knowledge_base_id: str, document_id: str
    ) -> None:
        async with self._get_kb_lock(knowledge_base_id):
            kb_cache = self._kb_caches.get(knowledge_base_id)
            if kb_cache is not None:
                kb_cache.remove_document(document_id)
                self._register_rollback_invalidation(session, knowledge_base_id)
                kb_cache.fingerprint = await self._get_kb_fingerprint(
                    session, knowledge_base_id
                )
                kb_cache.dirty = False

    def remove_document(self, knowledge_base_id: str, document_id: str) -> None:
        """Remove a document's vectors from the in-memory KB cache."""
        kb_cache = self._kb_caches.get(knowledge_base_id)
        if kb_cache is None:
            return
        removed = kb_cache.remove_document(document_id)
        if removed:
            kb_cache.dirty = True
            logger.debug(
                "Evicted %d vector(s) for doc=%s from cache kb=%s",
                removed,
                document_id,
                knowledge_base_id,
            )

    def invalidate_kb(self, knowledge_base_id: str) -> None:
        """Drop a knowledge base from the in-memory cache."""
        if self._kb_caches.pop(knowledge_base_id, None) is not None:
            logger.debug("Invalidated vector cache for kb=%s", knowledge_base_id)
        self._prune_unlocked_locks()

    def clear_cache(self) -> None:
        """Clear all cached knowledge base indices."""
        if self._kb_caches:
            logger.debug("Cleared vector cache (%d KB entries)", len(self._kb_caches))
        self._kb_caches.clear()
        self._prune_unlocked_locks()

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
        q_norm, q_valid = _normalize_vector(query_embedding)
        if not q_valid:
            return []

        async with self._get_kb_lock(knowledge_base_id):
            kb_cache = await self._load_kb_cache_unlocked(session, knowledge_base_id)
            kb_cache.rebuild_matrix()

            if kb_cache.matrix is None or not kb_cache.chunk_ids:
                return []

            if kb_cache.matrix.shape[1] != q_norm.shape[0]:
                raise ValueError(
                    f"Query embedding dimension ({q_norm.shape[0]}) does not match "
                    f"indexed dimension ({kb_cache.matrix.shape[1]})"
                )

            raw_sims = np.einsum("ij,j->i", kb_cache.matrix, q_norm)
            scores = np.clip(raw_sims, 0.0, 1.0)
            if kb_cache.valid_mask is not None:
                scores = np.where(kb_cache.valid_mask, scores, 0.0)

            snap_cids = list(kb_cache.chunk_ids)
            snap_dids = list(kb_cache.document_ids)

        allowed_doc_ids: Optional[Set[str]] = None
        if filters:
            if filters.get("document_id") is not None and not isinstance(
                filters["document_id"], dict
            ):
                val = filters["document_id"]
                allowed_doc_ids = set(val) if isinstance(val, (list, tuple, set)) else {val}
            if filters.get("document_ids") is not None:
                raw_dids = filters["document_ids"]
                if isinstance(raw_dids, (str, bytes)):
                    did_set = {raw_dids}
                elif isinstance(raw_dids, (list, tuple, set)):
                    did_set = set(raw_dids)
                else:
                    raise ValidationError(
                        "Filter 'document_ids' requires a list, tuple, or set of document IDs"
                    )
                allowed_doc_ids = (
                    did_set if allowed_doc_ids is None else (allowed_doc_ids & did_set)
                )

            for fn_key in ("filename", "document_filename"):
                fn_filter = filters.get(fn_key)
                if fn_filter is not None and not isinstance(fn_filter, dict):
                    fn_stmt = select(Document.id, Document.filename).filter(
                        Document.knowledge_base_id == knowledge_base_id
                    )
                    doc_rows = (await session.execute(fn_stmt)).all()
                    matched_fn_ids = {
                        did
                        for did, fname in doc_rows
                        if matches_metadata_filter(fname, fn_filter)
                    }
                    allowed_doc_ids = (
                        matched_fn_ids
                        if allowed_doc_ids is None
                        else (allowed_doc_ids & matched_fn_ids)
                    )

        if allowed_doc_ids is not None:
            if not allowed_doc_ids:
                return []
            doc_mask = np.array(
                [doc_id in allowed_doc_ids for doc_id in snap_dids],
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
                (snap_cids[int(i)], float(scores[int(i)])) for i in batch_idx
            ]
            batch_chunk_ids = [cid for cid, _ in batch_pairs]

            stmt = (
                select(Chunk, Document.filename)
                .outerjoin(Document, Chunk.document_id == Document.id)
                .filter(Chunk.id.in_(batch_chunk_ids))
            )
            rows = (await session.execute(stmt)).all()
            chunk_map = {chunk.id: (chunk, filename) for chunk, filename in rows}

            for cid, score in batch_pairs:
                entry = chunk_map.get(cid)
                if entry is None:
                    continue
                chunk, doc_filename = entry
                if filters and not chunk_matches_filters(chunk, doc_filename, filters):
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
                        "document_filename": doc_filename,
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
