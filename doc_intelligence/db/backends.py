"""First-party pluggable BaseVectorStore adapters for pgvector and Qdrant."""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import httpx
import numpy as np
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.db.models import Chunk, Document
from doc_intelligence.db.vector_store import BaseVectorStore, _normalize_vector
from doc_intelligence.exceptions import ConfigurationError, ProviderError, ValidationError
from doc_intelligence.utils import chunk_matches_filters

logger = logging.getLogger(__name__)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_QDRANT_UPSERT_BATCH = 256


def _validate_pg_ident(name: str, label: str) -> str:
    if not _IDENT_RE.match(name):
        raise ConfigurationError(f"Invalid PostgreSQL {label}: '{name}'")
    return name


_PG_RESERVED = {
    "all", "analyse", "analyze", "and", "any", "array", "as", "asc",
    "check", "column", "constraint", "create", "default", "desc",
    "distinct", "do", "else", "end", "except", "false", "fetch", "for",
    "from", "grant", "group", "having", "in", "index", "into", "is",
    "key", "limit", "not", "null", "offset", "on", "only", "or", "order",
    "primary", "references", "schema", "select", "table", "then", "to",
    "true", "union", "unique", "user", "using", "when", "where", "with",
}


def _q_pg_ident(name: str) -> str:
    if name == name.lower() and name not in _PG_RESERVED:
        return name
    return '"' + name.replace('"', '""') + '"'


def _format_pgvector_literal(vec: Union[Sequence[float], np.ndarray]) -> str:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        raise ValidationError("Embedding vector must be non-empty and finite")
    return "[" + ",".join(f"{float(v):.8g}" for v in arr) + "]"


def _extract_pushed_doc_ids(filters: Optional[Dict[str, Any]]) -> Optional[List[str]]:
    """Extract simple positive document_id / document_ids filters for backend SQL/Qdrant pushdown."""
    if not filters:
        return None
    allowed: Optional[set] = None
    if filters.get("document_id") is not None and not isinstance(
        filters["document_id"], dict
    ):
        val = filters["document_id"]
        allowed = set(val) if isinstance(val, (list, tuple, set)) else {str(val)}
    if filters.get("document_ids") is not None:
        raw = filters["document_ids"]
        dset = {str(raw)} if isinstance(raw, (str, bytes)) else {str(x) for x in raw}
        allowed = dset if allowed is None else (allowed & dset)
    return sorted(allowed) if allowed is not None else None


class PgVectorStore(BaseVectorStore):
    """
    PostgreSQL pgvector-backed BaseVectorStore using native `<=>` cosine distance.

    Requires PostgreSQL with the `vector` extension (`CREATE EXTENSION IF NOT EXISTS vector`).
    Call `await store.ensure_schema(session, dimension=1536)` during setup if managing DDL manually.
    """

    def __init__(
        self,
        *,
        table_name: str = "pgvector_embeddings",
        schema: Optional[str] = None,
    ) -> None:
        self.table_name = _validate_pg_ident(table_name, "table_name")
        self.schema = _validate_pg_ident(schema, "schema") if schema else None

    def _qualified(self, ident: str) -> str:
        q = _q_pg_ident(ident)
        return f"{_q_pg_ident(self.schema)}.{q}" if self.schema else q

    async def ensure_schema(
        self, session: AsyncSession, *, dimension: int = 1536, create_hnsw_index: bool = True
    ) -> None:
        """Create pgvector extension, embedding table, and optional HNSW cosine index."""
        await session.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        tbl = self._qualified(self.table_name)
        chunks_tbl = self._qualified("chunks")
        docs_tbl = self._qualified("documents")
        kbs_tbl = self._qualified("knowledge_bases")
        await session.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS {tbl} (
                    chunk_id VARCHAR(64) PRIMARY KEY REFERENCES {chunks_tbl}(id) ON DELETE CASCADE,
                    document_id VARCHAR(64) NOT NULL REFERENCES {docs_tbl}(id) ON DELETE CASCADE,
                    knowledge_base_id VARCHAR(64) NOT NULL REFERENCES {kbs_tbl}(id) ON DELETE CASCADE,
                    model_name VARCHAR(128) NOT NULL,
                    embedding vector({int(dimension)}) NOT NULL
                )
                """
            )
        )
        ix_kb = _q_pg_ident(f"ix_{self.table_name}_kb")
        await session.execute(
            text(
                f"CREATE INDEX IF NOT EXISTS {ix_kb} "
                f"ON {tbl} (knowledge_base_id)"
            )
        )
        if create_hnsw_index:
            if int(dimension) > 2000:
                logger.warning(
                    "Skipping pgvector HNSW index creation for %s because dimension=%d exceeds pgvector's 2000-dim limit",
                    self.table_name,
                    int(dimension),
                )
            else:
                ix_hnsw = _q_pg_ident(f"ix_{self.table_name}_hnsw")
                await session.execute(
                    text(
                        f"CREATE INDEX IF NOT EXISTS {ix_hnsw} "
                        f"ON {tbl} USING hnsw (embedding vector_cosine_ops)"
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
        tbl = self._qualified(self.table_name)
        stmt = text(
            f"""
            INSERT INTO {tbl}
                (chunk_id, document_id, knowledge_base_id, model_name, embedding)
            VALUES
                (:chunk_id, :document_id, :kb_id, :model_name, CAST(:vec AS vector))
            ON CONFLICT (chunk_id) DO UPDATE SET
                embedding = EXCLUDED.embedding,
                model_name = EXCLUDED.model_name
            """
        )
        params_batch = [
            {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "kb_id": knowledge_base_id,
                "model_name": model_name,
                "vec": _format_pgvector_literal(vector_list),
            }
            for chunk_id, document_id, vector_list, model_name in items
        ]
        await session.execute(stmt, params_batch)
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
        q_norm, q_valid = _normalize_vector(query_embedding)
        if not q_valid:
            return []

        pushed_doc_ids = _extract_pushed_doc_ids(filters)
        if pushed_doc_ids is not None and not pushed_doc_ids:
            return []

        tbl = self._qualified(self.table_name)
        q_lit = _format_pgvector_literal(q_norm)
        doc_clause = ""
        extra_params: Dict[str, Any] = {}
        if pushed_doc_ids is not None:
            placeholders = ", ".join(f":did_{i}" for i in range(len(pushed_doc_ids)))
            doc_clause = f" AND document_id IN ({placeholders})"
            for i, did in enumerate(pushed_doc_ids):
                extra_params[f"did_{i}"] = did

        page_size = max(limit * 4, 40)
        offset = 0
        results: List[Dict[str, Any]] = []
        doc_counts: Dict[str, int] = {}

        while len(results) < limit:
            stmt = text(
                f"""
                SELECT chunk_id, GREATEST(0.0, LEAST(1.0, 1.0 - (embedding <=> CAST(:q AS vector)))) AS score
                FROM {tbl}
                WHERE knowledge_base_id = :kb_id
                  {doc_clause}
                  AND (1.0 - (embedding <=> CAST(:q AS vector))) >= :min_score
                ORDER BY embedding <=> CAST(:q AS vector) ASC
                LIMIT :cand_limit OFFSET :cand_offset
                """
            )
            params = {
                "q": q_lit,
                "kb_id": knowledge_base_id,
                "min_score": float(min_score),
                "cand_limit": int(page_size),
                "cand_offset": int(offset),
                **extra_params,
            }
            rows = (await session.execute(stmt, params)).all()
            if not rows:
                break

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

            for cid, score in scored:
                if not np.isfinite(score):
                    continue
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

            if len(rows) < page_size:
                break
            offset += page_size
        return results

    async def delete_document(
        self, session: AsyncSession, knowledge_base_id: str, document_id: str
    ) -> None:
        tbl = self._qualified(self.table_name)
        await session.execute(
            text(
                f"DELETE FROM {tbl} "
                "WHERE knowledge_base_id = :kb_id AND document_id = :doc_id"
            ),
            {"kb_id": knowledge_base_id, "doc_id": document_id},
        )

    async def delete_knowledge_base(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> None:
        tbl = self._qualified(self.table_name)
        await session.execute(
            text(f"DELETE FROM {tbl} WHERE knowledge_base_id = :kb_id"),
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
        if resp.status_code == 409:
            info_resp = await client.get(
                f"{self.url}/collections/{self.collection_name}",
                headers=self._headers(),
            )
            if info_resp.status_code < 400:
                existing_size = (
                    ((info_resp.json().get("result") or {}).get("config") or {})
                    .get("params", {})
                    .get("vectors", {})
                    .get("size")
                )
                if existing_size is not None and int(existing_size) != int(dimension):
                    raise ValidationError(
                        f"Qdrant collection '{self.collection_name}' dimension ({existing_size}) "
                        f"does not match configured dimension ({dimension})"
                    )
        elif resp.status_code >= 400:
            raise ProviderError(
                f"Qdrant ensure_collection error ({resp.status_code}): {resp.text}"
            )

        for field_name in ("knowledge_base_id", "document_id"):
            await client.put(
                f"{self.url}/collections/{self.collection_name}/index",
                headers=self._headers(),
                json={"field_name": field_name, "field_schema": "keyword"},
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
        client = self._get_client()
        for start in range(0, len(items), _QDRANT_UPSERT_BATCH):
            batch = items[start : start + _QDRANT_UPSERT_BATCH]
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
                for chunk_id, document_id, vector_list, model_name in batch
            ]
            resp = await client.put(
                f"{self.url}/collections/{self.collection_name}/points?wait=true",
                headers=self._headers(),
                json={"points": points},
            )
            if resp.status_code >= 400:
                raise ProviderError(
                    f"Qdrant upsert error ({resp.status_code}): {resp.text}"
                )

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
        q_norm, q_valid = _normalize_vector(query_embedding)
        if not q_valid:
            return []

        pushed_doc_ids = _extract_pushed_doc_ids(filters)
        if pushed_doc_ids is not None and not pushed_doc_ids:
            return []

        client = self._get_client()
        q_vec = [float(v) for v in q_norm]
        must: List[Dict[str, Any]] = [
            {"key": "knowledge_base_id", "match": {"value": knowledge_base_id}}
        ]
        if pushed_doc_ids is not None:
            if len(pushed_doc_ids) == 1:
                must.append({"key": "document_id", "match": {"value": pushed_doc_ids[0]}})
            else:
                must.append({"key": "document_id", "match": {"any": pushed_doc_ids}})

        q_filter: Dict[str, Any] = {"must": must}
        page_size = max(limit * 4, 40)
        offset = 0
        results: List[Dict[str, Any]] = []
        doc_counts: Dict[str, int] = {}

        while len(results) < limit:
            payload: Dict[str, Any] = {
                "vector": q_vec,
                "filter": q_filter,
                "limit": page_size,
                "offset": offset,
                "with_payload": True,
            }
            if float(min_score) > 0.0:
                payload["score_threshold"] = float(min_score)

            resp = await client.post(
                f"{self.url}/collections/{self.collection_name}/points/search",
                headers=self._headers(),
                json=payload,
            )
            if resp.status_code >= 400:
                raise ProviderError(
                    f"Qdrant search error ({resp.status_code}): {resp.text}"
                )

            hits = resp.json().get("result") or []
            if not hits:
                break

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

            if len(hits) < page_size:
                break
            offset += page_size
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
