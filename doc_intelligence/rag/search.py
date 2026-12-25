"""KB-scoped semantic, lexical, and hybrid search service with optional reranking."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.config import DocIntelligenceConfig
from doc_intelligence.db.models import Chunk, Document, KnowledgeBase
from doc_intelligence.db.vector_store import BaseVectorStore
from doc_intelligence.utils import chunk_matches_filters
from doc_intelligence.exceptions import ValidationError
from doc_intelligence.ingestion.embeddings import EmbeddingService
from doc_intelligence.rag.hybrid import BM25SearchIndex, reciprocal_rank_fusion
from doc_intelligence.rag.reranker import BaseReranker
from doc_intelligence.repositories.document_repo import DocumentRepository
from doc_intelligence.repositories.knowledge_base_repo import KnowledgeBaseRepository
from doc_intelligence.schemas import DocumentChunk, SearchResponse

logger = logging.getLogger(__name__)


def _apply_per_doc_cap(
    rows: List[Dict[str, Any]],
    limit: int,
    max_per_document: Optional[int],
) -> List[Dict[str, Any]]:
    if not max_per_document or max_per_document <= 0:
        return rows[:limit]
    counts: Dict[str, int] = {}
    capped: List[Dict[str, Any]] = []
    for row in rows:
        did = row.get("document_id") or ""
        cnt = counts.get(did, 0)
        if cnt >= max_per_document:
            continue
        counts[did] = cnt + 1
        capped.append(row)
        if len(capped) >= limit:
            break
    return capped


class SearchService:
    """Semantic, lexical (BM25), and hybrid RRF search scoped to Knowledge Bases."""

    def __init__(
        self,
        *,
        config: DocIntelligenceConfig,
        kb_repo: KnowledgeBaseRepository,
        embedding_service: EmbeddingService,
        vector_store: BaseVectorStore,
        doc_repo: Optional[DocumentRepository] = None,
        bm25_index: Optional[BM25SearchIndex] = None,
        reranker: Optional[BaseReranker] = None,
    ) -> None:
        self.config = config
        self.kb_repo = kb_repo
        self.doc_repo = doc_repo or DocumentRepository()
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.bm25_index = bm25_index or BM25SearchIndex(
            max_cached_kbs=config.vector_cache_max_kbs
        )
        self.reranker = reranker

    async def _expand_neighbor_chunks(
        self,
        session: AsyncSession,
        rows: List[Dict[str, Any]],
        window: int,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if window <= 0 or not rows:
            return rows

        doc_ranges: Dict[str, List[Tuple[int, int]]] = {}
        for row in rows:
            did = row.get("document_id")
            cidx = row.get("chunk_index")
            if did is not None and cidx is not None:
                c = int(cidx)
                doc_ranges.setdefault(str(did), []).append((max(0, c - window), c + window))

        if not doc_ranges:
            return rows

        from sqlalchemy import or_, select

        range_clauses = []
        for did, bounds in doc_ranges.items():
            min_idx = min(lo for lo, _ in bounds)
            max_idx = max(hi for _, hi in bounds)
            range_clauses.append(
                (Chunk.document_id == did)
                & (Chunk.chunk_index >= min_idx)
                & (Chunk.chunk_index <= max_idx)
            )
        stmt = (
            select(Chunk, Document.filename)
            .outerjoin(Document, Chunk.document_id == Document.id)
            .filter(or_(*range_clauses))
            .order_by(Chunk.document_id, Chunk.chunk_index)
        )
        chunks_by_doc: Dict[str, Dict[int, Chunk]] = {}
        for chk, fname in (await session.execute(stmt)).all():
            if filters and not chunk_matches_filters(chk, fname, filters):
                continue
            chunks_by_doc.setdefault(chk.document_id, {})[chk.chunk_index] = chk

        expanded: List[Dict[str, Any]] = []
        covered_doc_indices: Dict[str, set] = {}
        for row in rows:
            did = row.get("document_id")
            cidx = row.get("chunk_index")
            if did is None or cidx is None:
                expanded.append(row)
                continue
            c = int(cidx)
            if c in covered_doc_indices.get(str(did), ()):
                continue
            lo, hi = max(0, c - window), c + window
            doc_chunks = chunks_by_doc.get(str(did), {})
            neighbors = [doc_chunks[i] for i in range(lo, hi + 1) if i in doc_chunks]
            if neighbors:
                item = dict(row)
                item["text"] = "\n\n".join(n.text for n in neighbors)
                meta = dict(item.get("metadata") or {})
                meta["expanded_chunk_indices"] = [n.chunk_index for n in neighbors]
                pages = sorted(
                    {
                        (n.meta_data or {}).get("page_number")
                        for n in neighbors
                        if (n.meta_data or {}).get("page_number") is not None
                    }
                )
                if pages:
                    meta["page_number"] = pages[0]
                    if len(pages) > 1:
                        meta["page_numbers"] = pages
                item["metadata"] = meta
                expanded.append(item)
                covered_doc_indices.setdefault(str(did), set()).update(
                    n.chunk_index for n in neighbors
                )
            else:
                expanded.append(row)
        return expanded

    async def retrieve_raw(
        self,
        session: AsyncSession,
        *,
        kb: KnowledgeBase,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
        max_per_document: Optional[int] = None,
        search_mode: Optional[str] = None,
        rerank: Optional[bool] = None,
        expand_neighbors: int = 0,
        query_embedding: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve raw chunk dicts for a single Knowledge Base using vector, keyword, or hybrid mode."""
        eff_limit = limit if limit is not None else self.config.default_retrieval_limit
        eff_min_score = (
            min_score
            if min_score is not None
            else self.config.default_min_similarity_score
        )
        eff_mode = (search_mode or self.config.default_search_mode).strip().lower()
        if eff_mode not in ("vector", "keyword", "hybrid"):
            raise ValidationError(
                f"Invalid search_mode '{eff_mode}': must be 'vector', 'keyword', or 'hybrid'"
            )

        use_rerank = (self.reranker is not None) if rerank is None else bool(rerank)
        cand_limit = max(eff_limit * 3, 20) if (eff_mode == "hybrid" or use_rerank) else eff_limit

        async def _get_q_arr() -> np.ndarray:
            if query_embedding is not None:
                return query_embedding
            vec = await self.embedding_service.generate_embedding(
                query, model=kb.embedding_model, provider=kb.embedding_provider
            )
            return np.asarray(vec, dtype=np.float32)

        raw_results: List[Dict[str, Any]]
        pre_min_score = 0.0 if (use_rerank and self.reranker is not None) else eff_min_score
        if eff_mode == "vector":
            q_arr = await _get_q_arr()
            raw_results = await self.vector_store.search(
                session=session,
                knowledge_base_id=kb.id,
                query_embedding=q_arr,
                limit=cand_limit,
                min_score=pre_min_score,
                filters=filters,
                max_per_document=None if use_rerank else max_per_document,
            )
        elif eff_mode == "keyword":
            raw_results = await self.bm25_index.search(
                session=session,
                knowledge_base_id=kb.id,
                query=query,
                limit=cand_limit,
                min_score=pre_min_score,
                filters=filters,
                max_per_document=None if use_rerank else max_per_document,
            )
        else:
            q_arr = await _get_q_arr()
            vec_hits = await self.vector_store.search(
                session=session,
                knowledge_base_id=kb.id,
                query_embedding=q_arr,
                limit=cand_limit,
                min_score=0.0,
                filters=filters,
                max_per_document=None,
            )
            lex_hits = await self.bm25_index.search(
                session=session,
                knowledge_base_id=kb.id,
                query=query,
                limit=cand_limit,
                min_score=0.0,
                filters=filters,
                max_per_document=None,
            )
            lex_ids = {r["chunk_id"] for r in lex_hits}
            vec_hits_kept = [
                r
                for r in vec_hits
                if float(r.get("similarity_score") or 0.0) >= pre_min_score
                or r["chunk_id"] in lex_ids
            ]
            raw_results = reciprocal_rank_fusion(
                [vec_hits_kept, lex_hits],
                limit=cand_limit,
            )
            if not (use_rerank and self.reranker is not None) and eff_min_score > 0.0:
                raw_results = [
                    r
                    for r in raw_results
                    if float(r.get("similarity_score") or 0.0) >= eff_min_score
                ]

        if use_rerank and self.reranker is not None and raw_results:
            raw_results = await self.reranker.rerank(
                query, raw_results, top_k=max(eff_limit * 2, eff_limit)
            )
            if eff_min_score > 0.0:
                raw_results = [
                    r
                    for r in raw_results
                    if float(r.get("similarity_score") or 0.0) >= eff_min_score
                ]

        capped = _apply_per_doc_cap(raw_results, eff_limit, max_per_document)
        if expand_neighbors > 0:
            capped = await self._expand_neighbor_chunks(
                session, capped, expand_neighbors, filters=filters
            )
        return capped

    async def search(
        self,
        session: AsyncSession,
        *,
        knowledge_base_id: str,
        query: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
        max_per_document: Optional[int] = None,
        search_mode: Optional[str] = None,
        rerank: Optional[bool] = None,
        expand_neighbors: int = 0,
    ) -> SearchResponse:
        """Search for similar chunks inside a knowledge base."""
        if not query or not query.strip():
            raise ValidationError("Query cannot be empty")

        kb = await self.kb_repo.get_or_raise(session, knowledge_base_id)
        eff_limit = limit if limit is not None else self.config.default_retrieval_limit
        eff_min_score = (
            min_score
            if min_score is not None
            else self.config.default_min_similarity_score
        )
        raw_results = await self.retrieve_raw(
            session,
            kb=kb,
            query=query,
            limit=eff_limit,
            min_score=eff_min_score,
            filters=filters,
            max_per_document=max_per_document,
            search_mode=search_mode,
            rerank=rerank,
            expand_neighbors=expand_neighbors,
        )

        chunks = [
            DocumentChunk(
                chunk_id=row["chunk_id"],
                text=row["text"],
                metadata={
                    "document_id": row.get("document_id"),
                    "document_filename": row.get("document_filename"),
                    "knowledge_base_id": row.get("knowledge_base_id"),
                    "chunk_index": row.get("chunk_index"),
                    **row.get("metadata", {}),
                },
                similarity_score=row.get("similarity_score"),
            )
            for row in raw_results
        ]

        logger.info(
            "Search kb=%s returned %d chunk(s) (mode=%s, limit=%d, min_score=%.2f)",
            kb.id,
            len(chunks),
            search_mode or self.config.default_search_mode,
            eff_limit,
            eff_min_score,
        )
        return SearchResponse(
            knowledge_base_id=kb.id,
            query=query,
            results=chunks,
            total_found=len(chunks),
        )
