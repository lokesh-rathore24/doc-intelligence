"""Async SQLAlchemy database engine and session lifecycle management."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from doc_intelligence.db.models import Base


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """Create parent directories for file-backed SQLite URLs if needed."""
    prefixes = ("sqlite+aiosqlite:///", "sqlite:///")
    for prefix in prefixes:
        if database_url.startswith(prefix):
            raw_path = database_url[len(prefix) :]
            if raw_path and raw_path != ":memory:" and not raw_path.startswith("file:"):
                Path(raw_path).expanduser().resolve().parent.mkdir(
                    parents=True, exist_ok=True
                )
            return


class Database:
    """Explicit database engine and session manager (no global state)."""

    def __init__(
        self,
        database_url: str = "sqlite+aiosqlite:///./rag_pipeline.db",
        echo: bool = False,
    ) -> None:
        self.database_url = database_url
        _ensure_sqlite_parent_dir(database_url)

        is_sqlite = "sqlite" in database_url
        is_memory = ":memory:" in database_url

        engine_kwargs = {"echo": echo}
        if is_sqlite:
            engine_kwargs["connect_args"] = {
                "check_same_thread": False,
                "timeout": 30,
            }
            if is_memory:
                engine_kwargs["poolclass"] = StaticPool

        self.engine: AsyncEngine = create_async_engine(database_url, **engine_kwargs)

        if is_sqlite:

            @event.listens_for(self.engine.sync_engine, "connect")
            def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        self.session_factory = async_sessionmaker(
            self.engine, class_=AsyncSession, expire_on_commit=False
        )

    async def init_db(self) -> None:
        """Create all tables if they do not exist."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield a transactional AsyncSession that commits or rolls back cleanly."""
        db_session = self.session_factory()
        try:
            yield db_session
            await db_session.commit()
        except Exception:
            await db_session.rollback()
            raise
        finally:
            await db_session.close()

    async def close(self) -> None:
        """Dispose the underlying SQLAlchemy engine."""
        await self.engine.dispose()
