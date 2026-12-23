"""Repository for KB-scoped Conversation and Message persistence."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.db.models import Conversation, Message
from doc_intelligence.exceptions import NotFoundError, ValidationError

logger = logging.getLogger(__name__)


class ConversationRepository:
    """Data access methods for Conversation and Message entities."""

    async def create(
        self,
        session: AsyncSession,
        *,
        knowledge_base_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        title: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> Conversation:
        conv = Conversation(
            id=str(uuid.uuid4()),
            knowledge_base_id=knowledge_base_id,
            agent_id=agent_id,
            title=title,
            meta_data=metadata or {},
        )
        session.add(conv)
        await session.flush()
        logger.debug(
            "Created conversation id=%s kb_id=%s agent_id=%s",
            conv.id,
            knowledge_base_id,
            agent_id,
        )
        return conv

    async def get(
        self, session: AsyncSession, conversation_id: str
    ) -> Optional[Conversation]:
        stmt = select(Conversation).filter(Conversation.id == conversation_id)
        return (await session.execute(stmt)).scalar_one_or_none()

    async def get_or_raise(
        self,
        session: AsyncSession,
        conversation_id: str,
        knowledge_base_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Conversation:
        conv = await self.get(session, conversation_id)
        if conv is None:
            raise NotFoundError(f"Conversation '{conversation_id}' not found")
        if (
            knowledge_base_id is not None
            and conv.knowledge_base_id != knowledge_base_id
        ):
            raise ValidationError(
                f"Conversation '{conversation_id}' belongs to a different knowledge base"
            )
        if agent_id is not None and conv.agent_id != agent_id:
            raise ValidationError(
                f"Conversation '{conversation_id}' belongs to a different agent"
            )
        return conv

    async def list_by_kb(
        self, session: AsyncSession, knowledge_base_id: str
    ) -> List[Conversation]:
        stmt = (
            select(Conversation)
            .filter(Conversation.knowledge_base_id == knowledge_base_id)
            .order_by(Conversation.updated_at.desc())
        )
        return list((await session.execute(stmt)).scalars().all())

    async def list_by_agent(
        self, session: AsyncSession, agent_id: str
    ) -> List[Conversation]:
        stmt = (
            select(Conversation)
            .filter(Conversation.agent_id == agent_id)
            .order_by(Conversation.updated_at.desc())
        )
        return list((await session.execute(stmt)).scalars().all())

    async def add_message(
        self,
        session: AsyncSession,
        *,
        conversation_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict] = None,
    ) -> Message:
        conv = await self.get(session, conversation_id)
        now = datetime.utcnow()
        if conv is not None and conv.updated_at is not None and now <= conv.updated_at:
            now = conv.updated_at + timedelta(microseconds=1)

        msg = Message(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            role=role,
            content=content,
            created_at=now,
            meta_data=metadata or {},
        )
        session.add(msg)

        if conv is not None:
            conv.updated_at = now
            if not conv.title and role == "user":
                conv.title = content[:80].strip()

        await session.flush()
        logger.debug(
            "Added message id=%s conversation_id=%s role=%s",
            msg.id,
            conversation_id,
            role,
        )
        return msg

    async def get_messages(
        self,
        session: AsyncSession,
        conversation_id: str,
        limit: Optional[int] = None,
    ) -> List[Message]:
        if limit is not None and limit > 0:
            # Fetch the most recent `limit` messages, then reverse back to chronological order
            stmt = (
                select(Message)
                .filter(Message.conversation_id == conversation_id)
                .order_by(Message.created_at.desc())
                .limit(limit)
            )
            rows = list((await session.execute(stmt)).scalars().all())
            rows.reverse()
            return rows

        stmt = (
            select(Message)
            .filter(Message.conversation_id == conversation_id)
            .order_by(Message.created_at)
        )
        return list((await session.execute(stmt)).scalars().all())

    async def delete(
        self,
        session: AsyncSession,
        conversation_id: str,
        knowledge_base_id: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Conversation:
        conv = await self.get_or_raise(
            session,
            conversation_id,
            knowledge_base_id=knowledge_base_id,
            agent_id=agent_id,
        )
        await session.delete(conv)
        await session.flush()
        logger.debug(
            "Deleted conversation id=%s kb_id=%s agent_id=%s",
            conv.id,
            conv.knowledge_base_id,
            conv.agent_id,
        )
        return conv
