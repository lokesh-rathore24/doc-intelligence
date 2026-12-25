"""Async SQLAlchemy database engine, URL normalization, and BYO DB lifecycle management."""

from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional

from sqlalchemy import event, inspect as sa_inspect, text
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
            raw_path = database_url[len(prefix) :].split("?", 1)[0]
            if (
                raw_path
                and raw_path != ":memory:"
                and not raw_path.startswith("file:")
                and "mode=memory" not in database_url
            ):
                Path(raw_path).expanduser().resolve().parent.mkdir(
                    parents=True, exist_ok=True
                )
            return


def _qualified_table(sync_conn, table_name: str, schema: Optional[str]) -> str:
    preparer = sync_conn.dialect.identifier_preparer
    q_table = preparer.quote(table_name)
    if schema:
        return f"{preparer.quote(schema)}.{q_table}"
    return q_table


def _reconcile_legacy_schema(sync_conn, schema: Optional[str]) -> bool:
    """
    Safely add columns introduced in newer releases to existing databases.

    Returns True if an older SQLite ``conversations`` table requires an
    out-of-transaction rebuild to drop ``NOT NULL`` on ``knowledge_base_id``.
    """
    inspector = sa_inspect(sync_conn)
    existing_tables = set(inspector.get_table_names(schema=schema))
    dialect_name = sync_conn.dialect.name
    needs_sqlite_conv_rebuild = False

    if "knowledge_bases" in existing_tables:
        kb_cols = {
            col["name"]
            for col in inspector.get_columns("knowledge_bases", schema=schema)
        }
        q_kb = _qualified_table(sync_conn, "knowledge_bases", schema)
        if "embedding_provider" not in kb_cols:
            sync_conn.execute(
                text(
                    f"ALTER TABLE {q_kb} ADD COLUMN embedding_provider "
                    "VARCHAR(32) NOT NULL DEFAULT 'openai'"
                )
            )
            sync_conn.execute(
                text(
                    f"UPDATE {q_kb} SET embedding_provider = 'gemini' "
                    "WHERE LOWER(embedding_model) LIKE 'gemini-%' "
                    "OR LOWER(embedding_model) LIKE 'text-embedding-004%' "
                    "OR LOWER(embedding_model) LIKE 'embedding-001%'"
                )
            )
            logger.info("Migrated legacy table 'knowledge_bases': added embedding_provider")
        if "llm_provider" not in kb_cols:
            sync_conn.execute(
                text(
                    f"ALTER TABLE {q_kb} ADD COLUMN llm_provider "
                    "VARCHAR(32) NOT NULL DEFAULT 'openai'"
                )
            )
            sync_conn.execute(
                text(
                    f"UPDATE {q_kb} SET llm_provider = 'gemini' "
                    "WHERE LOWER(llm_model) LIKE 'gemini-%' "
                    "OR LOWER(llm_model) LIKE 'models/gemini-%'"
                )
            )
            logger.info("Migrated legacy table 'knowledge_bases': added llm_provider")

    if "agents" in existing_tables:
        ag_cols = {
            col["name"] for col in inspector.get_columns("agents", schema=schema)
        }
        q_ag = _qualified_table(sync_conn, "agents", schema)
        if "llm_provider" not in ag_cols:
            sync_conn.execute(
                text(f"ALTER TABLE {q_ag} ADD COLUMN llm_provider VARCHAR(32)")
            )
            sync_conn.execute(
                text(
                    f"UPDATE {q_ag} SET llm_provider = 'gemini' "
                    "WHERE LOWER(llm_model) LIKE 'gemini-%' "
                    "OR LOWER(llm_model) LIKE 'models/gemini-%'"
                )
            )
            sync_conn.execute(
                text(
                    f"UPDATE {q_ag} SET llm_provider = 'openai' "
                    "WHERE llm_provider IS NULL AND ("
                    "LOWER(llm_model) LIKE 'gpt-%' "
                    "OR LOWER(llm_model) LIKE 'o1%' "
                    "OR LOWER(llm_model) LIKE 'o3%' "
                    "OR LOWER(llm_model) LIKE 'o4%')"
                )
            )
            logger.info("Migrated legacy table 'agents': added llm_provider")

    if "conversations" in existing_tables:
        conv_cols = {
            col["name"]: col
            for col in inspector.get_columns("conversations", schema=schema)
        }
        q_conv = _qualified_table(sync_conn, "conversations", schema)
        if "agent_id" not in conv_cols:
            if dialect_name in ("postgresql", "mysql", "mariadb"):
                q_agents = _qualified_table(sync_conn, "agents", schema)
                sync_conn.execute(
                    text(
                        f"ALTER TABLE {q_conv} ADD COLUMN agent_id VARCHAR(64) "
                        f"REFERENCES {q_agents}(id) ON DELETE SET NULL"
                    )
                )
            else:
                sync_conn.execute(
                    text(f"ALTER TABLE {q_conv} ADD COLUMN agent_id VARCHAR(64)")
                )
            existing_indexes = {
                idx.get("name")
                for idx in inspector.get_indexes("conversations", schema=schema)
            }
            if "ix_conversations_agent_id" not in existing_indexes:
                sync_conn.execute(
                    text(
                        f"CREATE INDEX ix_conversations_agent_id ON {q_conv} (agent_id)"
                    )
                )
            logger.info("Migrated legacy table 'conversations': added agent_id")

        kb_col = conv_cols.get("knowledge_base_id")
        if kb_col is not None and kb_col.get("nullable") is False:
            if dialect_name == "sqlite":
                needs_sqlite_conv_rebuild = True
            elif dialect_name == "postgresql":
                sync_conn.execute(
                    text(
                        f"ALTER TABLE {q_conv} ALTER COLUMN knowledge_base_id DROP NOT NULL"
                    )
                )
                logger.info(
                    "Migrated legacy PostgreSQL 'conversations.knowledge_base_id' to nullable"
                )
            elif dialect_name in ("mysql", "mariadb"):
                sync_conn.execute(
                    text(
                        f"ALTER TABLE {q_conv} MODIFY COLUMN knowledge_base_id VARCHAR(64) NULL"
                    )
                )
                logger.info(
                    "Migrated legacy MySQL 'conversations.knowledge_base_id' to nullable"
                )

    return needs_sqlite_conv_rebuild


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
        stripped_url = normalized_url.split("?", 1)[0].rstrip("/")
        is_memory = (
            ":memory:" in normalized_url
            or "mode=memory" in normalized_url
            or stripped_url in ("sqlite:", "sqlite+aiosqlite:")
        )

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

        needs_sqlite_conv_rebuild = False
        async with self.engine.begin() as conn:
            if self.schema:
                dialect_name = conn.dialect.name
                if dialect_name == "sqlite":
                    raise ConfigurationError(
                        f"Custom database schema ('{self.schema}') is not supported with SQLite URLs"
                    )
                if dialect_name in ("postgresql", "mysql", "mariadb"):
                    q_schema = conn.dialect.identifier_preparer.quote(self.schema)
                    await conn.execute(
                        text(f"CREATE SCHEMA IF NOT EXISTS {q_schema}")
                    )
                conn = await conn.execution_options(
                    schema_translate_map={None: self.schema}
                )
            await conn.run_sync(Base.metadata.create_all)
            needs_sqlite_conv_rebuild = await conn.run_sync(
                _reconcile_legacy_schema, self.schema
            )

        if needs_sqlite_conv_rebuild:
            await self._rebuild_sqlite_conversations_nullable()

        logger.info(
            "Database schema ready (url=%s, schema=%s)",
            redact_database_url(self.database_url),
            self.schema,
        )

    async def _rebuild_sqlite_conversations_nullable(self) -> None:
        """Rebuild legacy SQLite conversations table so knowledge_base_id allows NULL."""
        if self.engine is None:
            return
        async with self.engine.connect() as conn:
            ac = await conn.execution_options(isolation_level="AUTOCOMMIT")
            await ac.execute(text("PRAGMA foreign_keys=OFF"))
            try:
                await ac.execute(text("BEGIN IMMEDIATE"))
                await ac.execute(
                    text(
                        """
                        CREATE TABLE conversations__migrated (
                            id VARCHAR(64) NOT NULL PRIMARY KEY,
                            knowledge_base_id VARCHAR(64) REFERENCES knowledge_bases(id) ON DELETE CASCADE,
                            agent_id VARCHAR(64) REFERENCES agents(id) ON DELETE SET NULL,
                            title VARCHAR(255),
                            created_at DATETIME NOT NULL,
                            updated_at DATETIME NOT NULL,
                            meta_data JSON
                        )
                        """
                    )
                )
                await ac.execute(
                    text(
                        """
                        INSERT INTO conversations__migrated
                            (id, knowledge_base_id, agent_id, title, created_at, updated_at, meta_data)
                        SELECT
                            id, knowledge_base_id, agent_id, title, created_at, updated_at, meta_data
                        FROM conversations
                        """
                    )
                )
                await ac.execute(text("DROP TABLE conversations"))
                await ac.execute(
                    text("ALTER TABLE conversations__migrated RENAME TO conversations")
                )
                await ac.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_conversations_knowledge_base_id "
                        "ON conversations (knowledge_base_id)"
                    )
                )
                await ac.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_conversations_agent_id "
                        "ON conversations (agent_id)"
                    )
                )
                await ac.execute(text("COMMIT"))
                logger.info(
                    "Migrated legacy SQLite 'conversations' table to allow nullable knowledge_base_id"
                )
            except Exception:
                await ac.execute(text("ROLLBACK"))
                raise
            finally:
                await ac.execute(text("PRAGMA foreign_keys=ON"))

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield a transactional AsyncSession that commits or rolls back cleanly."""
        db_session = self.session_factory()
        try:
            if self.schema and not self._owns_engine:
                await db_session.connection(
                    execution_options={"schema_translate_map": {None: self.schema}}
                )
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
