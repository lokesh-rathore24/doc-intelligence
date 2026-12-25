"""Repository for Document and Chunk persistence scoped to Knowledge Bases."""

from __future__ import annotations

import logging
import uuid
from typing import Dict, List, Optional, Tuple

from sqlalchemy import delete as sa_delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.db.models import Chunk, Document, Embedding
from doc_intelligence.exceptions import NotFoundError

logger = logging.getLogger(__name__)


class DocumentRepository:
    """Data access methods for Document and Chunk entities."""

    async def create_document(
        self,
        session: AsyncSession,
        *,
        document_id: Optional[str] = None,
        knowledge_base_id: str,
        filename: str,
        file_path: str,
        content_type: Optional[str] = None,
        file_size: Optional[int] = None,
        content_hash: Optional[str] = None,
        status: str = "processing",
        metadata: Optional[Dict] = None,
    ) -> Document:
        doc = Document(
            id=document_id or str(uuid.uuid4()),
            knowledge_base_id=knowledge_base_id,
            filename=filename,
            file_path=file_path,
            content_type=content_type,
            file_size=file_size,
            content_hash=content_hash,
            status=status,
            meta_data=metadata or {},
        )
        session.add(doc)
        await session.flush()
        logger.debug(
            "Created document id=%s filename=%s kb_id=%s status=%s",
            doc.id,
            doc.filename,
            knowledge_base_id,
            status,
        )
        return doc

    async def add_chunks(
        self,
        session: AsyncSession,
        *,
        document_id: str,
        knowledge_base_id: str,
        chunks_data: List[Dict],
    ) -> List[Chunk]:
        chunks: List[Chunk] = []
        for idx, chunk_item in enumerate(chunks_data):
            chunk = Chunk(
                id=str(uuid.uuid4()),
                document_id=document_id,
                knowledge_base_id=knowledge_base_id,
                text=chunk_item["text"],
                chunk_index=idx,
                meta_data=chunk_item.get("metadata", {}),
            )
            session.add(chunk)
            chunks.append(chunk)
        await session.flush()
        logger.debug(
            "Persisted %d chunks for document_id=%s kb_id=%s",
            len(chunks),
            document_id,
            knowledge_base_id,
        )
        return chunks

    async def get(self, session: AsyncSession, document_id: str) -> Optional[Document]:
        stmt = select(Document).filter(Document.id == document_id)
        return (await session.execute(stmt)).scalar_one_or_none()

    async def get_or_raise(
        self,
        session: AsyncSession,
        document_id: str,
        knowledge_base_id: Optional[str] = None,
    ) -> Document:
        doc = await self.get(session, document_id)
        if doc is None or (
            knowledge_base_id is not None and doc.knowledge_base_id != knowledge_base_id
        ):
            raise NotFoundError(f"Document '{document_id}' not found")
        return doc

    async def find_by_hash(
        self,
        session: AsyncSession,
        knowledge_base_id: str,
        content_hash: str,
        *,
        statuses: Tuple[str, ...] = ("ready",),
    ) -> Optional[Document]:
        stmt = (
            select(Document)
            .filter(
                Document.knowledge_base_id == knowledge_base_id,
                Document.content_hash == content_hash,
                Document.status.in_(statuses),
            )
            .order_by(Document.uploaded_at.desc(), Document.id.desc())
            .limit(1)
        )
        return (await session.execute(stmt)).scalars().first()

    async def count_chunks(self, session: AsyncSession, document_id: str) -> int:
        stmt = select(func.count(Chunk.id)).filter(Chunk.document_id == document_id)
        return int((await session.execute(stmt)).scalar() or 0)

    async def list_by_kb(
        self,
        session: AsyncSession,
        knowledge_base_id: str,
        *,
        status: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Tuple[Document, int]]:
        counts_subq = (
            select(
                Chunk.document_id.label("doc_id"),
                func.count(Chunk.id).label("chunk_count"),
            )
            .filter(Chunk.knowledge_base_id == knowledge_base_id)
            .group_by(Chunk.document_id)
            .subquery()
        )
        stmt = (
            select(
                Document,
                func.coalesce(counts_subq.c.chunk_count, 0),
            )
            .outerjoin(counts_subq, counts_subq.c.doc_id == Document.id)
            .filter(Document.knowledge_base_id == knowledge_base_id)
        )
        if status is not None:
            stmt = stmt.filter(Document.status == status)
        stmt = stmt.order_by(Document.uploaded_at.desc()).offset(max(0, offset))
        if limit is not None and limit > 0:
            stmt = stmt.limit(limit)
        rows = (await session.execute(stmt)).all()
        return [(row[0], int(row[1])) for row in rows]

    async def delete_chunks_by_document(
        self, session: AsyncSession, document_id: str
    ) -> int:
        """Remove all Chunk rows and matching Embedding rows prior to re-indexing."""
        chunk_id_subq = select(Chunk.id).where(Chunk.document_id == document_id)
        await session.execute(
            sa_delete(Embedding).where(Embedding.chunk_id.in_(chunk_id_subq))
        )
        res = await session.execute(
            sa_delete(Chunk).where(Chunk.document_id == document_id)
        )
        await session.flush()
        return int(res.rowcount or 0)

    async def get_chunks_by_document(
        self, session: AsyncSession, document_id: str
    ) -> List[Chunk]:
        stmt = (
            select(Chunk)
            .filter(Chunk.document_id == document_id)
            .order_by(Chunk.chunk_index)
        )
        return list((await session.execute(stmt)).scalars().all())

    async def get_neighbor_chunks(
        self,
        session: AsyncSession,
        document_id: str,
        chunk_index: int,
        *,
        window: int = 1,
    ) -> List[Chunk]:
        """Fetch neighboring chunks within `[chunk_index - window, chunk_index + window]`."""
        if window <= 0:
            return []
        stmt = (
            select(Chunk)
            .filter(
                Chunk.document_id == document_id,
                Chunk.chunk_index >= max(0, chunk_index - window),
                Chunk.chunk_index <= chunk_index + window,
            )
            .order_by(Chunk.chunk_index)
        )
        return list((await session.execute(stmt)).scalars().all())

    async def delete(
        self,
        session: AsyncSession,
        document_id: str,
        knowledge_base_id: Optional[str] = None,
    ) -> Document:
        doc = await self.get_or_raise(session, document_id, knowledge_base_id)
        await session.delete(doc)
        await session.flush()
        logger.debug(
            "Deleted document id=%s kb_id=%s",
            doc.id,
            doc.knowledge_base_id,
        )
        return doc
