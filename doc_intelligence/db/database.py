"""Async SQLAlchemy database engine, URL normalization, and BYO DB lifecycle management."""

from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from doc_intelligence.db.models import Base
from doc_intelligence.exceptions import ConfigurationError
from doc_intelligence.logging import redact_database_url

logger = logging.getLogger(__name__)

_SCHEMA_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def normalize_async_database_url(database_url: str) -> str:
    """
    Normalize common sync-style SQLAlchemy URLs to async drivers when no driver is specified.

    Explicit driver URLs (e.g., ``postgresql+psycopg://``, ``mysql+asyncmy://``,
    ``sqlite+aiosqlite://``) are preserved unchanged.
    """
    if not database_url or not database_url.strip():
        raise ConfigurationError("database_url cannot be empty")

    url = database_url.strip()
    if url.startswith("postgres://"):
        return "postgresql+asyncpg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+asyncpg://" + url[len("postgresql://") :]
    if url.startswith("mysql://"):
        return "mysql+aiomysql://" + url[len("mysql://") :]
    if url.startswith("sqlite://"):
        return "sqlite+aiosqlite://" + url[len("sqlite://") :]
    return url


def _validate_schema_name(schema: str) -> str:
    if not _SCHEMA_NAME_RE.match(schema):
        raise ConfigurationError(
            f"Invalid database schema '{schema}': must match ^[A-Za-z_][A-Za-z0-9_]*$"
        )
    return schema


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
    """
    Explicit database engine and session manager.

    Supports:
    - Custom SQLAlchemy async URLs (SQLite, PostgreSQL, MySQL, etc.)
    - Custom ``engine_options`` (pool_size, max_overflow, pool_pre_ping, connect_args, ...)
    - Custom database ``schema`` via SQLAlchemy ``schema_translate_map``
    - Bringing an existing ``AsyncEngine`` or ``async_sessionmaker`` (not disposed on close)
    """

    def __init__(
        self,
        database_url: str = "sqlite+aiosqlite:///./rag_pipeline.db",
        *,
        echo: bool = False,
        engine: Optional[AsyncEngine] = None,
        session_factory: Optional[async_sessionmaker] = None,
        engine_options: Optional[Dict[str, Any]] = None,
        schema: Optional[str] = None,
        auto_create_tables: bool = True,
    ) -> None:
        self.schema = _validate_schema_name(schema) if schema else None
        self.auto_create_tables = auto_create_tables
        self._owns_engine = engine is None and session_factory is None

        if session_factory is not None:
            self.session_factory = session_factory
            self.engine: Optional[AsyncEngine] = engine or session_factory.kw.get("bind")
            self.database_url = (
                str(self.engine.url) if self.engine is not None else database_url
            )
            return

        if engine is not None:
            self.engine = engine
            self.database_url = str(engine.url)
            self.session_factory = async_sessionmaker(
                self.engine, class_=AsyncSession, expire_on_commit=False
            )
            return

        normalized_url = normalize_async_database_url(database_url)
        self.database_url = normalized_url
        _ensure_sqlite_parent_dir(normalized_url)

        is_sqlite = normalized_url.startswith("sqlite")
        is_memory = ":memory:" in normalized_url

        kwargs: Dict[str, Any] = {"echo": echo}
        if is_sqlite:
            default_connect_args: Dict[str, Any] = {
                "check_same_thread": False,
                "timeout": 30,
            }
            if engine_options and "connect_args" in engine_options:
                default_connect_args.update(engine_options["connect_args"])
            kwargs["connect_args"] = default_connect_args
            if is_memory:
                kwargs["poolclass"] = StaticPool
        else:
            kwargs["pool_pre_ping"] = True

        if engine_options:
            for k, v in engine_options.items():
                if is_sqlite and k == "connect_args":
                    continue
                kwargs[k] = v

        if self.schema:
            exec_opts = dict(kwargs.get("execution_options") or {})
            exec_opts["schema_translate_map"] = {None: self.schema}
            kwargs["execution_options"] = exec_opts

        self.engine = create_async_engine(normalized_url, **kwargs)

        if is_sqlite:

            @event.listens_for(self.engine.sync_engine, "connect")
            def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        self.session_factory = async_sessionmaker(
            self.engine, class_=AsyncSession, expire_on_commit=False
        )
        logger.debug(
            "Initialized Database engine (url=%s, schema=%s, auto_create=%s)",
            redact_database_url(normalized_url),
            self.schema,
            self.auto_create_tables,
        )

    async def init_db(self) -> None:
        """Create schema (if applicable) and tables unless auto_create_tables=False."""
        if not self.auto_create_tables or self.engine is None:
            logger.debug(
                "Skipping table creation (auto_create_tables=%s)",
                self.auto_create_tables,
            )
            return

        async with self.engine.begin() as conn:
            if self.schema:
                dialect_name = conn.dialect.name
                if dialect_name in ("postgresql", "mysql"):
                    await conn.execute(
                        text(f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"')
                        if dialect_name == "postgresql"
                        else text(f"CREATE SCHEMA IF NOT EXISTS `{self.schema}`")
                    )
                conn = await conn.execution_options(
                    schema_translate_map={None: self.schema}
                )
            await conn.run_sync(Base.metadata.create_all)
        logger.info(
            "Database schema ready (url=%s, schema=%s)",
            redact_database_url(self.database_url),
            self.schema,
        )

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield a transactional AsyncSession that commits or rolls back cleanly."""
        db_session = self.session_factory()
        if self.schema and not self._owns_engine:
            await db_session.connection(
                execution_options={"schema_translate_map": {None: self.schema}}
            )
        try:
            yield db_session
            await db_session.commit()
        except Exception:
            await db_session.rollback()
            raise
        finally:
            await db_session.close()

    async def close(self) -> None:
        """Dispose the SQLAlchemy engine only if owned by this Database instance."""
        if self._owns_engine and self.engine is not None:
            await self.engine.dispose()
            logger.debug(
                "Disposed Database engine (url=%s)",
                redact_database_url(self.database_url),
            )
