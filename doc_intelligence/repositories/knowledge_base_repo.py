"""Repository for KnowledgeBase persistence operations."""

from __future__ import annotations

import logging
import uuid
from typing import Dict, List, Optional, Tuple

from doc_intelligence.utils import UNSET, utc_now

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.db.models import Document, KnowledgeBase
from doc_intelligence.exceptions import ConflictError, NotFoundError

logger = logging.getLogger(__name__)


class KnowledgeBaseRepository:
    """Data access methods for KnowledgeBase entities."""

    async def create(
        self,
        session: AsyncSession,
        *,
        name: str,
        description: Optional[str] = None,
        system_prompt: Optional[str] = None,
        embedding_provider: str = "openai",
        embedding_model: str,
        llm_provider: str = "openai",
        llm_model: str,
        chunk_size: int,
        chunk_overlap: int,
        min_chunk_size: int,
        chunking_strategy: str,
        metadata: Optional[Dict] = None,
    ) -> KnowledgeBase:
        existing = await self.get_by_name(session, name)
        if existing is not None:
            raise ConflictError(f"Knowledge base with name '{name}' already exists")

        kb = KnowledgeBase(
            id=str(uuid.uuid4()),
            name=name,
            description=description,
            system_prompt=system_prompt,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            llm_provider=llm_provider,
            llm_model=llm_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_size=min_chunk_size,
            chunking_strategy=chunking_strategy,
            meta_data=metadata or {},
        )
        session.add(kb)
        try:
            async with session.begin_nested():
                await session.flush()
        except IntegrityError as exc:
            raise ConflictError(
                f"Knowledge base with name '{name}' already exists"
            ) from exc
        logger.debug("Created knowledge base id=%s name=%s", kb.id, kb.name)
        return kb

    async def get(self, session: AsyncSession, kb_id: str) -> Optional[KnowledgeBase]:
        stmt = select(KnowledgeBase).filter(KnowledgeBase.id == kb_id)
        return (await session.execute(stmt)).scalar_one_or_none()

    async def get_or_raise(self, session: AsyncSession, kb_id: str) -> KnowledgeBase:
        kb = await self.get(session, kb_id)
        if kb is None:
            raise NotFoundError(f"Knowledge base '{kb_id}' not found")
        return kb

    async def get_by_name(
        self, session: AsyncSession, name: str
    ) -> Optional[KnowledgeBase]:
        stmt = select(KnowledgeBase).filter(KnowledgeBase.name == name)
        return (await session.execute(stmt)).scalar_one_or_none()

    async def list_with_counts(
        self,
        session: AsyncSession,
        *,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Tuple[KnowledgeBase, int]]:
        counts_subq = (
            select(
                Document.knowledge_base_id.label("kb_id"),
                func.count(Document.id).label("doc_count"),
            )
            .group_by(Document.knowledge_base_id)
            .subquery()
        )
        stmt = (
            select(
                KnowledgeBase,
                func.coalesce(counts_subq.c.doc_count, 0),
            )
            .outerjoin(counts_subq, counts_subq.c.kb_id == KnowledgeBase.id)
            .order_by(KnowledgeBase.created_at.desc())
            .offset(max(0, offset))
        )
        if limit is not None and limit > 0:
            stmt = stmt.limit(limit)
        rows = (await session.execute(stmt)).all()
        return [(row[0], int(row[1])) for row in rows]

    async def count_documents(self, session: AsyncSession, kb_id: str) -> int:
        stmt = select(func.count(Document.id)).filter(
            Document.knowledge_base_id == kb_id
        )
        return int((await session.execute(stmt)).scalar() or 0)

    async def update(
        self,
        session: AsyncSession,
        kb_id: str,
        *,
        name: Optional[str] = UNSET,
        description: Optional[str] = UNSET,
        system_prompt: Optional[str] = UNSET,
        llm_provider: Optional[str] = UNSET,
        llm_model: Optional[str] = UNSET,
        chunk_size: Optional[int] = UNSET,
        chunk_overlap: Optional[int] = UNSET,
        min_chunk_size: Optional[int] = UNSET,
        chunking_strategy: Optional[str] = UNSET,
        metadata: Optional[Dict] = UNSET,
    ) -> KnowledgeBase:
        kb = await self.get_or_raise(session, kb_id)
        if name is not UNSET and name is not None and name != kb.name:
            conflict = await self.get_by_name(session, name)
            if conflict is not None:
                raise ConflictError(
                    f"Knowledge base with name '{name}' already exists"
                )
            kb.name = name
        if description is not UNSET:
            kb.description = description
        if system_prompt is not UNSET:
            kb.system_prompt = system_prompt
        if llm_provider is not UNSET and llm_provider is not None:
            kb.llm_provider = llm_provider
        if llm_model is not UNSET and llm_model is not None:
            kb.llm_model = llm_model
        if chunk_size is not UNSET and chunk_size is not None:
            kb.chunk_size = chunk_size
        if chunk_overlap is not UNSET and chunk_overlap is not None:
            kb.chunk_overlap = chunk_overlap
        if min_chunk_size is not UNSET and min_chunk_size is not None:
            kb.min_chunk_size = min_chunk_size
        if chunking_strategy is not UNSET and chunking_strategy is not None:
            kb.chunking_strategy = chunking_strategy
        if metadata is not UNSET:
            kb.meta_data = metadata

        kb.updated_at = utc_now()
        try:
            async with session.begin_nested():
                await session.flush()
        except IntegrityError as exc:
            raise ConflictError(
                f"Knowledge base with name '{kb.name}' already exists"
            ) from exc
        logger.debug("Updated knowledge base id=%s name=%s", kb.id, kb.name)
        return kb

    async def delete(self, session: AsyncSession, kb_id: str) -> KnowledgeBase:
        kb = await self.get_or_raise(session, kb_id)
        await session.delete(kb)
        await session.flush()
        logger.debug("Deleted knowledge base id=%s name=%s", kb.id, kb.name)
        return kb
