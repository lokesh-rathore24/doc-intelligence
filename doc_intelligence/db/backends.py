"""First-party pluggable BaseVectorStore adapters for pgvector and Qdrant."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.db.models import Chunk, Document
from doc_intelligence.db.vector_store import BaseVectorStore
from doc_intelligence.exceptions import ConfigurationError, ProviderError
from doc_intelligence.utils import chunk_matches_filters

logger = logging.getLogger(__name__)


def _format_pgvector_literal(vec: Sequence[float] | np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    return "[" + ",".join(f"{float(v):.8g}" for v in arr) + "]"


class PgVectorStore(BaseVectorStore):
    """
    PostgreSQL pgvector-backed BaseVectorStore using native `<=>` cosine distance.

    Requires PostgreSQL with the `vector` extension (`CREATE EXTENSION IF NOT EXISTS vector`).
    Call `await store.ensure_schema(session, dimension=1536)` during setup if managing DDL manually.
    """

    def __init__(self, *, table_name: str = "pgvector_embeddings") -> None:
        if not table_name.replace("_", "").isalnum():
            raise ConfigurationError(f"Invalid pgvector table name: {table_name}")
        self.table_name = table_name

    async def ensure_schema(
        self, session: AsyncSession, *, dimension: int = 1536, create_hnsw_index: bool = True
    ) -> None:
        """Create pgvector extension, embedding table, and optional HNSW cosine index."""
        await session.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await session.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    chunk_id VARCHAR(64) PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                    document_id VARCHAR(64) NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    knowledge_base_id VARCHAR(64) NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
                    model_name VARCHAR(128) NOT NULL,
                    embedding vector({int(dimension)}) NOT NULL
                )
                """
            )
        )
        await session.execute(
            text(
                f"CREATE INDEX IF NOT EXISTS ix_{self.table_name}_kb "
                f"ON {self.table_name} (knowledge_base_id)"
            )
        )
        if create_hnsw_index:
            await session.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS ix_{self.table_name}_hnsw "
                    f"ON {self.table_name} USING hnsw (embedding vector_cosine_ops)"
                )
            )
        await session.flush()

    async def add_embeddings(
        self,
        session: AsyncSession,
        knowledge_base_id: str,
        items: Sequence[Tuple[str, str, List[float], str]],
    ) -> None:
        if not items:
            return
        stmt = text(
            f"""
            INSERT INTO {self.table_name}
                (chunk_id, document_id, knowledge_base_id, model_name, embedding)
            VALUES
                (:chunk_id, :document_id, :kb_id, :model_name, CAST(:vec AS vector))
            ON CONFLICT (chunk_id) DO UPDATE SET
                embedding = EXCLUDED.embedding,
                model_name = EXCLUDED.model_name
            """
        )
        for chunk_id, document_id, vector_list, model_name in items:
            await session.execute(
                stmt,
                {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "kb_id": knowledge_base_id,
                    "model_name": model_name,
                    "vec": _format_pgvector_literal(vector_list),
                },
            )
        await session.flush()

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
        cand_limit = max(limit * 4, 40)
        q_lit = _format_pgvector_literal(query_embedding)
        stmt = text(
            f"""
            SELECT chunk_id, GREATEST(0.0, LEAST(1.0, 1.0 - (embedding <=> CAST(:q AS vector)))) AS score
            FROM {self.table_name}
            WHERE knowledge_base_id = :kb_id
              AND (1.0 - (embedding <=> CAST(:q AS vector))) >= :min_score
            ORDER BY embedding <=> CAST(:q AS vector) ASC
            LIMIT :cand_limit
            """
        )
        rows = (
            await session.execute(
                stmt,
                {
                    "q": q_lit,
                    "kb_id": knowledge_base_id,
                    "min_score": float(min_score),
                    "cand_limit": int(cand_limit),
                },
            )
        ).all()
        if not rows:
            return []

        scored = [(r[0], float(r[1])) for r in rows]
        chunk_ids = [cid for cid, _ in scored]
        c_stmt = (
            select(Chunk, Document.filename)
            .outerjoin(Document, Chunk.document_id == Document.id)
            .filter(Chunk.id.in_(chunk_ids))
        )
        chunk_map = {
            c.id: (c, fn) for c, fn in (await session.execute(c_stmt)).all()
        }

        results: List[Dict[str, Any]] = []
        doc_counts: Dict[str, int] = {}
        for cid, score in scored:
            entry = chunk_map.get(cid)
            if entry is None:
                continue
            chunk, doc_filename = entry
            if filters and not chunk_matches_filters(chunk, doc_filename, filters):
                continue
            if max_per_document and max_per_document > 0:
                cnt = doc_counts.get(chunk.document_id, 0)
                if cnt >= max_per_document:
                    continue
                doc_counts[chunk.document_id] = cnt + 1
            results.append(
                {
                    "chunk_id": cid,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    "document_id": chunk.document_id,
                    "knowledge_base_id": chunk.knowledge_base_id,
                    "document_filename": doc_filename,
                    "similarity_score": score,
                    "metadata": chunk.meta_data or {},
                }
            )
            if len(results) >= limit:
                break
        return results

    async def delete_document(
        self, session: AsyncSession, knowledge_base_id: str, document_id: str
    ) -> None:
        await session.execute(
            text(
                f"DELETE FROM {self.table_name} "
                "WHERE knowledge_base_id = :kb_id AND document_id = :doc_id"
            ),
            {"kb_id": knowledge_base_id, "doc_id": document_id},
        )

    async def delete_knowledge_base(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> None:
        await session.execute(
            text(
                f"DELETE FROM {self.table_name} WHERE knowledge_base_id = :kb_id"
            ),
            {"kb_id": knowledge_base_id},
        )


class QdrantVectorStore(BaseVectorStore):
    """Qdrant REST API adapter implementing BaseVectorStore (using httpx)."""

    def __init__(
        self,
        *,
        url: str = "http://localhost:6333",
        collection_name: str = "doc_intelligence",
        api_key: Optional[str] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.collection_name = collection_name
        self.api_key = api_key
        self._client = http_client
        self._owns_client = http_client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=30.0)
        return self._client

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        return headers

    async def ensure_collection(self, *, dimension: int) -> None:
        client = self._get_client()
        resp = await client.put(
            f"{self.url}/collections/{self.collection_name}",
            headers=self._headers(),
            json={
                "vectors": {
                    "size": int(dimension),
                    "distance": "Cosine",
                }
            },
        )
        if resp.status_code >= 400 and resp.status_code != 409:
            raise ProviderError(
                f"Qdrant ensure_collection error ({resp.status_code}): {resp.text}"
            )

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        try:
            return str(uuid.UUID(chunk_id))
        except ValueError:
            return str(uuid.uuid5(uuid.NAMESPACE_OID, chunk_id))

    async def add_embeddings(
        self,
        session: AsyncSession,
        knowledge_base_id: str,
        items: Sequence[Tuple[str, str, List[float], str]],
    ) -> None:
        if not items:
            return
        points = [
            {
                "id": self._point_id(chunk_id),
                "vector": [float(v) for v in vector_list],
                "payload": {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "knowledge_base_id": knowledge_base_id,
                    "model_name": model_name,
                },
            }
            for chunk_id, document_id, vector_list, model_name in items
        ]
        client = self._get_client()
        resp = await client.put(
            f"{self.url}/collections/{self.collection_name}/points?wait=true",
            headers=self._headers(),
            json={"points": points},
        )
        if resp.status_code >= 400:
            raise ProviderError(f"Qdrant upsert error ({resp.status_code}): {resp.text}")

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
        client = self._get_client()
        q_vec = [float(v) for v in np.asarray(query_embedding, dtype=np.float32).reshape(-1)]
        q_filter: Dict[str, Any] = {
            "must": [
                {"key": "knowledge_base_id", "match": {"value": knowledge_base_id}}
            ]
        }
        resp = await client.post(
            f"{self.url}/collections/{self.collection_name}/points/search",
            headers=self._headers(),
            json={
                "vector": q_vec,
                "filter": q_filter,
                "limit": max(limit * 4, 40),
                "with_payload": True,
                "score_threshold": float(min_score),
            },
        )
        if resp.status_code >= 400:
            raise ProviderError(f"Qdrant search error ({resp.status_code}): {resp.text}")

        hits = (resp.json().get("result") or [])
        if not hits:
            return []

        scored = [
            (
                str((h.get("payload") or {}).get("chunk_id") or h["id"]),
                max(0.0, min(1.0, float(h.get("score") or 0.0))),
            )
            for h in hits
        ]
        c_stmt = (
            select(Chunk, Document.filename)
            .outerjoin(Document, Chunk.document_id == Document.id)
            .filter(Chunk.id.in_([cid for cid, _ in scored]))
        )
        chunk_map = {
            c.id: (c, fn) for c, fn in (await session.execute(c_stmt)).all()
        }

        results: List[Dict[str, Any]] = []
        doc_counts: Dict[str, int] = {}
        for cid, score in scored:
            entry = chunk_map.get(cid)
            if entry is None:
                continue
            chunk, doc_filename = entry
            if filters and not chunk_matches_filters(chunk, doc_filename, filters):
                continue
            if max_per_document and max_per_document > 0:
                cnt = doc_counts.get(chunk.document_id, 0)
                if cnt >= max_per_document:
                    continue
                doc_counts[chunk.document_id] = cnt + 1
            results.append(
                {
                    "chunk_id": cid,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    "document_id": chunk.document_id,
                    "knowledge_base_id": chunk.knowledge_base_id,
                    "document_filename": doc_filename,
                    "similarity_score": score,
                    "metadata": chunk.meta_data or {},
                }
            )
            if len(results) >= limit:
                break
        return results

    async def delete_document(
        self, session: AsyncSession, knowledge_base_id: str, document_id: str
    ) -> None:
        client = self._get_client()
        resp = await client.post(
            f"{self.url}/collections/{self.collection_name}/points/delete?wait=true",
            headers=self._headers(),
            json={
                "filter": {
                    "must": [
                        {"key": "knowledge_base_id", "match": {"value": knowledge_base_id}},
                        {"key": "document_id", "match": {"value": document_id}},
                    ]
                }
            },
        )
        if resp.status_code >= 400:
            raise ProviderError(
                f"Qdrant delete_document error ({resp.status_code}): {resp.text}"
            )

    async def delete_knowledge_base(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> None:
        client = self._get_client()
        resp = await client.post(
            f"{self.url}/collections/{self.collection_name}/points/delete?wait=true",
            headers=self._headers(),
            json={
                "filter": {
                    "must": [
                        {"key": "knowledge_base_id", "match": {"value": knowledge_base_id}}
                    ]
                }
            },
        )
        if resp.status_code >= 400:
            raise ProviderError(
                f"Qdrant delete_knowledge_base error ({resp.status_code}): {resp.text}"
            )

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
