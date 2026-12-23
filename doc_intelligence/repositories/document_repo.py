"""Repository for Document and Chunk persistence scoped to Knowledge Bases."""

from __future__ import annotations

import logging
import uuid
from typing import Dict, List, Optional, Tuple

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.db.models import Chunk, Document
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
        self, session: AsyncSession, knowledge_base_id: str, content_hash: str
    ) -> Optional[Document]:
        stmt = select(Document).filter(
            Document.knowledge_base_id == knowledge_base_id,
            Document.content_hash == content_hash,
            Document.status == "ready",
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def count_chunks(self, session: AsyncSession, document_id: str) -> int:
        stmt = select(func.count(Chunk.id)).filter(Chunk.document_id == document_id)
        return int((await session.execute(stmt)).scalar() or 0)

    async def list_by_kb(
        self, session: AsyncSession, knowledge_base_id: str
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
            .order_by(Document.uploaded_at.desc())
        )
        rows = (await session.execute(stmt)).all()
        return [(row[0], int(row[1])) for row in rows]

    async def get_chunks_by_document(
        self, session: AsyncSession, document_id: str
    ) -> List[Chunk]:
        stmt = (
            select(Chunk)
            .filter(Chunk.document_id == document_id)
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
