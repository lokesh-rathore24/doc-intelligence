"""Lexical BM25 indexing and Reciprocal Rank Fusion (RRF) for hybrid search."""

from __future__ import annotations

import asyncio
import logging
import math
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.db.models import Chunk, Document
from doc_intelligence.exceptions import ValidationError
from doc_intelligence.utils import chunk_matches_filters, tokenize

logger = logging.getLogger(__name__)


@dataclass
class _BM25KBCache:
    chunk_ids: List[str] = field(default_factory=list)
    document_ids: List[str] = field(default_factory=list)
    doc_lengths: List[int] = field(default_factory=list)
    avg_dl: float = 1.0
    postings: Dict[str, List[Tuple[int, int]]] = field(default_factory=dict)
    fingerprint: Optional[Tuple[int, Optional[datetime], int]] = None


class BM25SearchIndex:
    """In-memory per-KB BM25 lexical index backed by SQLAlchemy chunk storage."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        max_cached_kbs: Optional[int] = 64,
    ) -> None:
        if max_cached_kbs is not None and max_cached_kbs < 1:
            raise ValueError("max_cached_kbs must be >= 1 or None")
        self.k1 = k1
        self.b = b
        self.max_cached_kbs = max_cached_kbs
        self._caches: OrderedDict[str, _BM25KBCache] = OrderedDict()
        self._locks: Dict[str, asyncio.Lock] = {}
        self._epochs: Dict[str, int] = {}

    def _get_lock(self, knowledge_base_id: str) -> asyncio.Lock:
        lock = self._locks.get(knowledge_base_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[knowledge_base_id] = lock
        return lock

    async def _fingerprint(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> Tuple[int, Optional[datetime], int]:
        stmt = select(
            func.count(Chunk.id),
            func.max(Chunk.created_at),
            func.coalesce(func.sum(func.length(Chunk.text)), 0),
        ).filter(Chunk.knowledge_base_id == knowledge_base_id)
        row = (await session.execute(stmt)).one()
        return int(row[0] or 0), row[1], int(row[2] or 0)

    async def _load_kb(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> _BM25KBCache:
        async with self._get_lock(knowledge_base_id):
            epoch_at_start = self._epochs.get(knowledge_base_id, 0)
            fp = await self._fingerprint(session, knowledge_base_id)
            cached = self._caches.get(knowledge_base_id)
            if cached is not None and cached.fingerprint == fp:
                self._caches.move_to_end(knowledge_base_id)
                return cached

            stmt = (
                select(Chunk.id, Chunk.document_id, Chunk.text)
                .filter(Chunk.knowledge_base_id == knowledge_base_id)
                .execution_options(yield_per=1000)
            )
            stream = await session.stream(stmt)

            chunk_ids: List[str] = []
            document_ids: List[str] = []
            doc_lengths: List[int] = []
            postings: Dict[str, List[Tuple[int, int]]] = {}
            total_len = 0

            async for cid, did, text in stream:
                idx = len(chunk_ids)
                tokens = tokenize(text or "")
                dl = len(tokens)
                chunk_ids.append(cid)
                document_ids.append(did)
                doc_lengths.append(dl)
                total_len += dl
                for term, tf in Counter(tokens).items():
                    postings.setdefault(term, []).append((idx, tf))

            avg_dl = (total_len / len(chunk_ids)) if chunk_ids else 1.0
            index = _BM25KBCache(
                chunk_ids=chunk_ids,
                document_ids=document_ids,
                doc_lengths=doc_lengths,
                avg_dl=max(1.0, avg_dl),
                postings=postings,
                fingerprint=fp,
            )
            if self._epochs.get(knowledge_base_id, 0) == epoch_at_start:
                self._caches[knowledge_base_id] = index
                self._caches.move_to_end(knowledge_base_id)
                if self.max_cached_kbs is not None:
                    while len(self._caches) > self.max_cached_kbs:
                        evicted, _ = self._caches.popitem(last=False)
                        lk = self._locks.get(evicted)
                        if lk is not None and not lk.locked():
                            self._locks.pop(evicted, None)
            return index

    def invalidate_kb(self, knowledge_base_id: str) -> None:
        self._epochs[knowledge_base_id] = self._epochs.get(knowledge_base_id, 0) + 1
        self._caches.pop(knowledge_base_id, None)
        lk = self._locks.get(knowledge_base_id)
        if lk is not None and not lk.locked():
            self._locks.pop(knowledge_base_id, None)

    def clear_cache(self) -> None:
        for kb_id in list(self._caches.keys()) + list(self._epochs.keys()):
            self._epochs[kb_id] = self._epochs.get(kb_id, 0) + 1
        self._caches.clear()
        stale_locks = [k for k, lk in self._locks.items() if not lk.locked()]
        for k in stale_locks:
            self._locks.pop(k, None)

    async def search(
        self,
        session: AsyncSession,
        *,
        knowledge_base_id: str,
        query: str,
        limit: int = 10,
        min_score: float = 0.0,
        filters: Optional[Dict[str, Any]] = None,
        max_per_document: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Run BM25 lexical search over chunks in a Knowledge Base returning normalized scores in (0, 1]."""
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        index = await self._load_kb(session, knowledge_base_id)
        n_docs = len(index.chunk_ids)
        if n_docs == 0:
            return []

        allowed_doc_ids: Optional[set] = None
        if filters:
            if filters.get("document_id") is not None and not isinstance(
                filters["document_id"], dict
            ):
                val = filters["document_id"]
                allowed_doc_ids = set(val) if isinstance(val, (list, tuple, set)) else {val}
            if filters.get("document_ids") is not None:
                raw_dids = filters["document_ids"]
                did_set = (
                    {raw_dids}
                    if isinstance(raw_dids, (str, bytes))
                    else set(raw_dids)
                )
                allowed_doc_ids = (
                    did_set if allowed_doc_ids is None else (allowed_doc_ids & did_set)
                )
            if allowed_doc_ids is not None and not allowed_doc_ids:
                return []

        raw_scores: Dict[int, float] = {}
        matched_counts: Dict[int, int] = {}
        unique_q = list(dict.fromkeys(q_tokens))
        idf_floor = 0.7 if n_docs <= 3 else 0.0
        for term in unique_q:
            plist = index.postings.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = max(idf_floor, math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)))
            for doc_idx, tf in plist:
                if (
                    allowed_doc_ids is not None
                    and index.document_ids[doc_idx] not in allowed_doc_ids
                ):
                    continue
                dl = index.doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / index.avg_dl))
                bm25 = idf * ((tf * (self.k1 + 1.0)) / max(1e-9, denom))
                raw_scores[doc_idx] = raw_scores.get(doc_idx, 0.0) + bm25
                matched_counts[doc_idx] = matched_counts.get(doc_idx, 0) + 1

        if not raw_scores:
            return []

        n_q = max(1, len(unique_q))
        ranked = sorted(raw_scores.items(), key=lambda x: x[1], reverse=True)

        results: List[Dict[str, Any]] = []
        document_counts: Dict[str, int] = {}
        batch_size = max(limit * 4, 50)

        for offset in range(0, len(ranked), batch_size):
            batch = ranked[offset : offset + batch_size]
            batch_pairs = []
            for idx, score in batch:
                cov = matched_counts.get(idx, 1) / n_q
                # Calibrated bounded [0, 1] score without collapsing on small KBs
                norm_score = min(1.0, 0.4 * cov + 0.6 * (score / (score + 0.5)))
                batch_pairs.append((index.chunk_ids[idx], norm_score, score))

            stmt = (
                select(Chunk, Document.filename)
                .outerjoin(Document, Chunk.document_id == Document.id)
                .filter(Chunk.id.in_([cid for cid, _, _ in batch_pairs]))
            )
            rows = (await session.execute(stmt)).all()
            chunk_map = {c.id: (c, fn) for c, fn in rows}

            for cid, norm_score, raw_score in batch_pairs:
                if norm_score < min_score:
                    continue
                entry = chunk_map.get(cid)
                if entry is None:
                    continue
                chunk, doc_filename = entry
                if filters and not chunk_matches_filters(chunk, doc_filename, filters):
                    continue

                doc_id = chunk.document_id
                if max_per_document and max_per_document > 0:
                    cnt = document_counts.get(doc_id, 0)
                    if cnt >= max_per_document:
                        continue
                    document_counts[doc_id] = cnt + 1

                results.append(
                    {
                        "chunk_id": cid,
                        "text": chunk.text,
                        "chunk_index": chunk.chunk_index,
                        "document_id": doc_id,
                        "knowledge_base_id": chunk.knowledge_base_id,
                        "document_filename": doc_filename,
                        "similarity_score": norm_score,
                        "lexical_score": raw_score,
                        "metadata": chunk.meta_data or {},
                    }
                )
                if len(results) >= limit:
                    return results

            # Since score saturation decreases monotonically with raw_score, stop if upper bound < min_score
            last_raw = batch[-1][1]
            max_possible_remaining = 0.4 + 0.6 * (last_raw / (last_raw + 0.5))
            if max_possible_remaining < min_score:
                break

        return results


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Dict[str, Any]]],
    *,
    k: int = 60,
    limit: Optional[int] = None,
    weights: Optional[Sequence[float]] = None,
) -> List[Dict[str, Any]]:
    """
    Combine multiple ranked chunk result lists via Reciprocal Rank Fusion (RRF).

    Returns deduplicated dicts ordered by descending fused RRF score, preserving the
    strongest calibrated similarity_score alongside `rrf_score`.
    """
    if not ranked_lists:
        return []

    eff_weights = (
        list(weights) if weights is not None else [1.0] * len(ranked_lists)
    )
    if len(eff_weights) != len(ranked_lists):
        raise ValidationError(
            f"weights length ({len(eff_weights)}) must match ranked_lists length ({len(ranked_lists)})"
        )
    max_possible = sum(eff_weights) / (k + 1)

    fused_scores: Dict[str, float] = {}
    best_items: Dict[str, Dict[str, Any]] = {}
    best_sim: Dict[str, float] = {}

    for list_idx, results in enumerate(ranked_lists):
        weight = eff_weights[list_idx]
        for rank, item in enumerate(results, 1):
            cid = item["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + weight / (k + rank)
            sim = float(item.get("similarity_score") or 0.0)
            if cid not in best_items:
                best_items[cid] = dict(item)
                best_sim[cid] = sim
            else:
                best_sim[cid] = max(best_sim[cid], sim)
                for key in ("lexical_score", "vector_score"):
                    if key in item and key not in best_items[cid]:
                        best_items[cid][key] = item[key]

    ordered = sorted(
        fused_scores.items(),
        key=lambda kv: (kv[1], best_sim.get(kv[0], 0.0)),
        reverse=True,
    )
    if limit is not None and limit > 0:
        ordered = ordered[:limit]

    merged: List[Dict[str, Any]] = []
    for cid, rrf_val in ordered:
        entry = best_items[cid]
        rrf_norm = min(1.0, rrf_val / max_possible) if max_possible > 0 else 0.0
        entry["rrf_score"] = rrf_val
        entry["rrf_score_norm"] = rrf_norm
        entry["similarity_score"] = best_sim.get(cid, 0.0)
        merged.append(entry)
    return merged
