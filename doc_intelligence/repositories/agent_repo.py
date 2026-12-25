"""Repository for Agent persistence and Knowledge Base assignments."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence

from doc_intelligence.utils import UNSET, utc_now

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from doc_intelligence.db.models import Agent, AgentKnowledgeBase, KnowledgeBase
from doc_intelligence.exceptions import ConflictError, NotFoundError

logger = logging.getLogger(__name__)


def _dedupe_preserve_order(items: Sequence[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


class AgentRepository:
    """Data access methods for Agent entities and their KB links."""

    async def _validate_kbs_exist(
        self, session: AsyncSession, kb_ids: Sequence[str]
    ) -> List[str]:
        unique_ids = _dedupe_preserve_order(kb_ids)
        if not unique_ids:
            return []
        stmt = select(KnowledgeBase.id).filter(KnowledgeBase.id.in_(unique_ids))
        existing_ids = set((await session.execute(stmt)).scalars().all())
        missing = [kb_id for kb_id in unique_ids if kb_id not in existing_ids]
        if missing:
            raise NotFoundError(f"Knowledge base(s) not found: {missing}")
        return unique_ids

    async def create(
        self,
        session: AsyncSession,
        *,
        name: str,
        system_prompt: str,
        description: Optional[str] = None,
        knowledge_base_ids: Optional[Sequence[str]] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        use_knowledge_base: bool = True,
        retrieval_limit: int = 10,
        min_similarity_score: float = 0.3,
        max_per_document: Optional[int] = 3,
        default_filters: Optional[Dict] = None,
        metadata: Optional[Dict] = None,
    ) -> Agent:
        existing = await self.get_by_name(session, name)
        if existing is not None:
            raise ConflictError(f"Agent with name '{name}' already exists")

        valid_kb_ids = await self._validate_kbs_exist(
            session, knowledge_base_ids or []
        )
        agent_id = str(uuid.uuid4())
        agent = Agent(
            id=agent_id,
            name=name,
            description=description,
            system_prompt=system_prompt,
            llm_provider=llm_provider,
            llm_model=llm_model,
            temperature=temperature,
            max_tokens=max_tokens,
            use_knowledge_base=use_knowledge_base,
            retrieval_limit=retrieval_limit,
            min_similarity_score=min_similarity_score,
            max_per_document=max_per_document,
            default_filters=default_filters,
            meta_data=metadata or {},
        )
        session.add(agent)
        try:
            async with session.begin_nested():
                await session.flush()
        except IntegrityError as exc:
            raise ConflictError(f"Agent with name '{name}' already exists") from exc

        base_time = utc_now()
        for idx, kb_id in enumerate(valid_kb_ids):
            session.add(
                AgentKnowledgeBase(
                    agent_id=agent_id,
                    knowledge_base_id=kb_id,
                    created_at=base_time + timedelta(microseconds=idx),
                )
            )
        await session.flush()
        logger.debug(
            "Created agent id=%s name=%s kb_count=%d",
            agent_id,
            name,
            len(valid_kb_ids),
        )
        return await self.get_or_raise(session, agent_id)

    async def get(self, session: AsyncSession, agent_id: str) -> Optional[Agent]:
        stmt = (
            select(Agent)
            .options(selectinload(Agent.knowledge_base_links))
            .filter(Agent.id == agent_id)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def get_or_raise(self, session: AsyncSession, agent_id: str) -> Agent:
        agent = await self.get(session, agent_id)
        if agent is None:
            raise NotFoundError(f"Agent '{agent_id}' not found")
        return agent

    async def get_by_name(
        self, session: AsyncSession, name: str
    ) -> Optional[Agent]:
        stmt = (
            select(Agent)
            .options(selectinload(Agent.knowledge_base_links))
            .filter(Agent.name == name)
        )
        return (await session.execute(stmt)).scalar_one_or_none()

    async def list_agents(
        self,
        session: AsyncSession,
        knowledge_base_id: Optional[str] = None,
        *,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Agent]:
        stmt = select(Agent).options(selectinload(Agent.knowledge_base_links))
        if knowledge_base_id is not None:
            stmt = stmt.join(
                AgentKnowledgeBase, AgentKnowledgeBase.agent_id == Agent.id
            ).filter(AgentKnowledgeBase.knowledge_base_id == knowledge_base_id)
        stmt = stmt.order_by(Agent.created_at.desc()).offset(max(0, offset))
        if limit is not None and limit > 0:
            stmt = stmt.limit(limit)
        return list((await session.execute(stmt)).scalars().unique().all())

    async def set_knowledge_bases(
        self,
        session: AsyncSession,
        agent: Agent,
        knowledge_base_ids: Sequence[str],
    ) -> Agent:
        valid_kb_ids = await self._validate_kbs_exist(session, knowledge_base_ids)
        agent.knowledge_base_links.clear()
        await session.flush()

        base_time = utc_now()
        for idx, kb_id in enumerate(valid_kb_ids):
            agent.knowledge_base_links.append(
                AgentKnowledgeBase(
                    agent_id=agent.id,
                    knowledge_base_id=kb_id,
                    created_at=base_time + timedelta(microseconds=idx),
                )
            )
        agent.updated_at = utc_now()
        await session.flush()
        logger.debug(
            "Updated agent id=%s knowledge_base_ids=%s",
            agent.id,
            valid_kb_ids,
        )
        return await self.get_or_raise(session, agent.id)

    async def attach_knowledge_base(
        self, session: AsyncSession, agent_id: str, kb_id: str
    ) -> Agent:
        agent = await self.get_or_raise(session, agent_id)
        await self._validate_kbs_exist(session, [kb_id])
        if kb_id not in agent.knowledge_base_ids:
            agent.knowledge_base_links.append(
                AgentKnowledgeBase(
                    agent_id=agent.id,
                    knowledge_base_id=kb_id,
                    created_at=utc_now(),
                )
            )
            agent.updated_at = utc_now()
            await session.flush()
            logger.debug("Attached kb_id=%s to agent_id=%s", kb_id, agent_id)
        return await self.get_or_raise(session, agent.id)

    async def detach_knowledge_base(
        self, session: AsyncSession, agent_id: str, kb_id: str
    ) -> Agent:
        agent = await self.get_or_raise(session, agent_id)
        remaining = [link for link in agent.knowledge_base_links if link.knowledge_base_id != kb_id]
        if len(remaining) != len(agent.knowledge_base_links):
            agent.knowledge_base_links[:] = remaining
            agent.updated_at = utc_now()
            await session.flush()
            logger.debug("Detached kb_id=%s from agent_id=%s", kb_id, agent_id)
        return await self.get_or_raise(session, agent.id)

    async def update(
        self,
        session: AsyncSession,
        agent_id: str,
        *,
        name: Optional[str] = UNSET,
        description: Optional[str] = UNSET,
        system_prompt: Optional[str] = UNSET,
        knowledge_base_ids: Optional[Sequence[str]] = UNSET,
        llm_provider: Optional[str] = UNSET,
        llm_model: Optional[str] = UNSET,
        temperature: Optional[float] = UNSET,
        max_tokens: Optional[int] = UNSET,
        use_knowledge_base: Optional[bool] = UNSET,
        retrieval_limit: Optional[int] = UNSET,
        min_similarity_score: Optional[float] = UNSET,
        max_per_document: Optional[int] = UNSET,
        default_filters: Optional[Dict] = UNSET,
        metadata: Optional[Dict] = UNSET,
    ) -> Agent:
        agent = await self.get_or_raise(session, agent_id)
        if name is not UNSET and name is not None and name != agent.name:
            conflict = await self.get_by_name(session, name)
            if conflict is not None:
                raise ConflictError(f"Agent with name '{name}' already exists")
            agent.name = name
        if description is not UNSET:
            agent.description = description
        if system_prompt is not UNSET and system_prompt is not None:
            agent.system_prompt = system_prompt
        if llm_provider is not UNSET:
            agent.llm_provider = llm_provider
        if llm_model is not UNSET:
            agent.llm_model = llm_model
        if temperature is not UNSET and temperature is not None:
            agent.temperature = temperature
        if max_tokens is not UNSET:
            agent.max_tokens = max_tokens
        if use_knowledge_base is not UNSET and use_knowledge_base is not None:
            agent.use_knowledge_base = use_knowledge_base
        if retrieval_limit is not UNSET and retrieval_limit is not None:
            agent.retrieval_limit = retrieval_limit
        if min_similarity_score is not UNSET and min_similarity_score is not None:
            agent.min_similarity_score = min_similarity_score
        if max_per_document is not UNSET:
            agent.max_per_document = max_per_document
        if default_filters is not UNSET:
            agent.default_filters = default_filters
        if metadata is not UNSET:
            agent.meta_data = metadata

        if knowledge_base_ids is not UNSET and knowledge_base_ids is not None:
            await self.set_knowledge_bases(session, agent, knowledge_base_ids)
            return await self.get_or_raise(session, agent.id)

        agent.updated_at = utc_now()
        try:
            async with session.begin_nested():
                await session.flush()
        except IntegrityError as exc:
            raise ConflictError(f"Agent with name '{agent.name}' already exists") from exc
        logger.debug("Updated agent id=%s name=%s", agent.id, agent.name)
        return await self.get_or_raise(session, agent.id)

    async def delete(self, session: AsyncSession, agent_id: str) -> Agent:
        agent = await self.get_or_raise(session, agent_id)
        await session.delete(agent)
        await session.flush()
        logger.debug("Deleted agent id=%s name=%s", agent.id, agent.name)
        return agent
