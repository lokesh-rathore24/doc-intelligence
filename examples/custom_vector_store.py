"""Example showing how to plug in a custom BaseVectorStore implementation.

This keeps Knowledge Bases, Documents, Chunks, Agents, and Conversations in
SQLAlchemy while delegating vector indexing and similarity search to your own
vector backend (e.g., pgvector, Qdrant, Chroma, or a custom index).
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from doc_intelligence import AsyncDocIntelligence, BaseVectorStore
from doc_intelligence.db.models import Chunk


class CustomInMemoryVectorStore(BaseVectorStore):
    """Minimal custom BaseVectorStore storing vectors per KB outside the SQL BLOB table."""

    def __init__(self) -> None:
        # kb_id -> {chunk_id: (document_id, unit_vector)}
        self._store: Dict[str, Dict[str, Tuple[str, np.ndarray]]] = {}

    async def add_embeddings(
        self,
        session: AsyncSession,
        knowledge_base_id: str,
        items: Sequence[Tuple[str, str, List[float], str]],
    ) -> None:
        bucket = self._store.setdefault(knowledge_base_id, {})
        for chunk_id, document_id, vector, _model_name in items:
            arr = np.asarray(vector, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            unit = arr / norm if norm > 0 else arr
            bucket[chunk_id] = (document_id, unit)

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
        bucket = self._store.get(knowledge_base_id, {})
        if not bucket:
            return []

        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return []
        q = q / q_norm

        scored: List[Tuple[str, float]] = []
        for cid, (_doc_id, vec) in bucket.items():
            sim = float(np.clip((np.dot(vec, q) + 1.0) / 2.0, 0.0, 1.0))
            if sim >= min_score:
                scored.append((cid, sim))
        scored.sort(key=lambda item: item[1], reverse=True)

        top_pairs = scored[:limit]
        if not top_pairs:
            return []

        stmt = (
            select(Chunk)
            .options(selectinload(Chunk.document))
            .filter(Chunk.id.in_([cid for cid, _ in top_pairs]))
        )
        chunks = {c.id: c for c in (await session.execute(stmt)).scalars().all()}

        results: List[Dict[str, Any]] = []
        for cid, score in top_pairs:
            chunk = chunks.get(cid)
            if chunk is None:
                continue
            results.append(
                {
                    "chunk_id": cid,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    "document_id": chunk.document_id,
                    "knowledge_base_id": chunk.knowledge_base_id,
                    "document_filename": (
                        chunk.document.filename if chunk.document else None
                    ),
                    "similarity_score": score,
                    "metadata": chunk.meta_data or {},
                }
            )
        return results

    async def delete_document(
        self, session: AsyncSession, knowledge_base_id: str, document_id: str
    ) -> None:
        bucket = self._store.get(knowledge_base_id, {})
        for cid in [k for k, (d_id, _) in bucket.items() if d_id == document_id]:
            bucket.pop(cid, None)

    async def delete_knowledge_base(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> None:
        self._store.pop(knowledge_base_id, None)


async def main() -> None:
    async with AsyncDocIntelligence(
        database_url="sqlite+aiosqlite:///:memory:",
        storage_dir=None,
        vector_store=CustomInMemoryVectorStore(),
    ) as di:
        kb = await di.create_knowledge_base("Custom Vector KB")
        await di.upload_text(
            kb.id,
            "Pluggable BaseVectorStore lets you use pgvector, Qdrant, or Chroma.",
            title="vectors.txt",
        )
        res = await di.search(kb.id, "pgvector Qdrant", limit=1)
        print("Top hit:", res.results[0].text, res.results[0].similarity_score)


if __name__ == "__main__":
    asyncio.run(main())
