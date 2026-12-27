"""Database dialects, schema migration, and vector store backend tests."""

from __future__ import annotations

import pickle
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import select
from sqlalchemy.dialects import mysql, postgresql, sqlite
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import selectinload
from sqlalchemy.schema import CreateTable

from doc_intelligence import (
    AsyncDocIntelligence,
    Base,
    BaseVectorStore,
    ConfigurationError,
    Database,
    DocIntelligenceConfig,
    PgVectorStore,
    ValidationError,
    normalize_async_database_url,
)
from doc_intelligence.db.models import Chunk, Embedding
from doc_intelligence.db.vector_store import VectorStore, _VEC_MAGIC
from tests.fakes import FakeAsyncOpenAI


def test_vector_cosine_similarity():
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v3 = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    assert VectorStore._cosine_similarity(v1, v2) == pytest.approx(1.0, abs=1e-5)
    assert VectorStore._cosine_similarity(v1, v3) == pytest.approx(0.0, abs=1e-5)


def test_vector_store_safe_binary_and_orthogonal_cosine():
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_orth = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    v_opp = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    assert VectorStore._cosine_similarity(v1, v1) == pytest.approx(1.0, abs=1e-5)
    assert VectorStore._cosine_similarity(v1, v_orth) == pytest.approx(0.0, abs=1e-5)
    assert VectorStore._cosine_similarity(v1, v_opp) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.asyncio
async def test_legacy_pickle_rejected_by_default_and_migrated(tmp_path: Path):
    fake_openai = FakeAsyncOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'vec_sec.db'}",
        storage_dir=None,
        openai_api_key="test-key",
    )
    async with AsyncDocIntelligence(cfg, openai_client=fake_openai) as client:
        kb = await client.create_knowledge_base("Sec KB")
        await client.upload_text(kb.id, "Safe binary embedding test.", title="sec.txt")

        async with client.database.session() as session:
            emb = (await session.execute(select(Embedding))).scalar_one()
            assert bytes(emb.embedding_vector).startswith(_VEC_MAGIC)
            emb.embedding_vector = pickle.dumps(np.ones(32, dtype=np.float32))

        client.vector_store.clear_cache()
        with pytest.raises(ValidationError, match="Legacy pickled embedding"):
            await client.search(kb.id, "Safe binary", min_score=0.0)

        converted = await client.migrate_legacy_vectors(kb.id)
        assert converted == 1
        res = await client.search(kb.id, "Safe binary", min_score=0.0)
        assert res.total_found == 1


@pytest.mark.asyncio
async def test_vector_store_compact_cache_lru_eviction_and_streaming_batches(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("DOC_INTEL_VECTOR_CACHE_MAX_KBS", "2")
    cfg_bounded = DocIntelligenceConfig.from_env()
    assert cfg_bounded.vector_cache_max_kbs == 2

    monkeypatch.setenv("DOC_INTEL_VECTOR_CACHE_MAX_KBS", "none")
    cfg_unbounded = DocIntelligenceConfig.from_env()
    assert cfg_unbounded.vector_cache_max_kbs is None

    monkeypatch.setenv("DOC_INTEL_VECTOR_CACHE_MAX_KBS", "-5")
    with pytest.raises(ConfigurationError):
        DocIntelligenceConfig.from_env()
    monkeypatch.delenv("DOC_INTEL_VECTOR_CACHE_MAX_KBS", raising=False)

    fake_openai = FakeAsyncOpenAI()
    config = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'lru_mem.db'}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key="test-key",
        default_chunk_size=60,
        default_chunk_overlap=10,
        default_min_chunk_size=10,
        embedding_batch_size=2,
        vector_cache_max_kbs=2,
    )

    async with AsyncDocIntelligence(config, openai_client=fake_openai) as client:
        kb1 = await client.create_knowledge_base("KB Alpha")
        kb2 = await client.create_knowledge_base("KB Beta")
        kb3 = await client.create_knowledge_base("KB Gamma")

        long_text = "\n\n".join(
            f"Paragraph {i} describes isolated memory batching for vector stores."
            for i in range(6)
        )
        doc1 = await client.upload_text(kb1.id, long_text, title="alpha.txt")
        assert doc1.chunk_count >= 3
        await client.upload_text(kb2.id, "Beta policy notes.", title="beta.txt")
        await client.upload_text(kb3.id, "Gamma architecture notes.", title="gamma.txt")

        assert len(client.vector_store._kb_caches) == 0
        await client.search(kb1.id, "memory batching", min_score=0.0)
        cache1 = client.vector_store._kb_caches[kb1.id]
        assert cache1._pending == {}
        assert cache1.matrix is not None

        await client.search(kb2.id, "Beta", min_score=0.0)
        await client.search(kb3.id, "Gamma", min_score=0.0)
        assert list(client.vector_store._kb_caches.keys()) == [kb2.id, kb3.id]

        res1 = await client.search(kb1.id, "memory batching", min_score=0.0)
        assert res1.total_found >= 1
        assert list(client.vector_store._kb_caches.keys()) == [kb3.id, kb1.id]

        await client.delete_document(doc1.id, kb_id=kb1.id)
        assert client.vector_store._kb_caches[kb1.id].matrix is None

        c_res = await client.chat(
            kb2.id, "Summarize beta policy notes in one short line.", min_score=0.0
        )
        await client.chat(
            kb2.id, "Second turn message.", conversation_id=c_res.conversation_id
        )
        summaries = await client.list_conversations(kb2.id)
        assert len(summaries) == 1
        assert summaries[0].message_count == 4
        assert summaries[0].preview.startswith("Summarize beta policy")


def test_database_url_normalization_and_cross_dialect_ddl():
    assert (
        normalize_async_database_url("postgres://user:pw@host:5432/db")
        == "postgresql+asyncpg://user:pw@host:5432/db"
    )
    assert (
        normalize_async_database_url("postgresql://user:pw@host:5432/db")
        == "postgresql+asyncpg://user:pw@host:5432/db"
    )
    assert (
        normalize_async_database_url("mysql://user:pw@host:3306/db")
        == "mysql+aiomysql://user:pw@host:3306/db"
    )
    assert (
        normalize_async_database_url("sqlite:///./custom.db")
        == "sqlite+aiosqlite:///./custom.db"
    )
    assert (
        normalize_async_database_url("postgresql+psycopg://user:pw@host:5432/db")
        == "postgresql+psycopg://user:pw@host:5432/db"
    )
    with pytest.raises(ConfigurationError):
        normalize_async_database_url("   ")

    for dialect in (sqlite.dialect(), postgresql.dialect(), mysql.dialect()):
        for table in Base.metadata.sorted_tables:
            ddl = str(CreateTable(table).compile(dialect=dialect))
            assert table.name in ddl

    with pytest.raises(ConfigurationError):
        Database("sqlite+aiosqlite:///:memory:", schema="bad-schema;drop")

    db_with_opts = Database(
        "sqlite+aiosqlite:///:memory:",
        schema="doc_intel",
        engine_options={"connect_args": {"timeout": 15}},
    )
    assert db_with_opts.schema == "doc_intel"


def test_config_from_env_database_settings(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/mydb")
    monkeypatch.setenv("DOC_INTEL_DB_SCHEMA", "doc_intel")
    monkeypatch.setenv("DOC_INTEL_AUTO_CREATE_TABLES", "false")
    monkeypatch.setenv("DOC_INTEL_ENGINE_OPTIONS", '{"pool_size": 8, "max_overflow": 4}')

    cfg = DocIntelligenceConfig.from_env()
    assert cfg.database_url == "postgresql://u:p@localhost:5432/mydb"
    assert cfg.database_schema == "doc_intel"
    assert cfg.auto_create_tables is False
    assert cfg.database_engine_options == {"pool_size": 8, "max_overflow": 4}

    monkeypatch.setenv("DOC_INTEL_ENGINE_OPTIONS", "not-json")
    with pytest.raises(ConfigurationError):
        DocIntelligenceConfig.from_env()


@pytest.mark.asyncio
async def test_bring_your_own_async_engine_and_session_factory(tmp_path: Path):
    db_file = tmp_path / "shared_app.db"
    external_engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}")
    external_session_factory = async_sessionmaker(
        external_engine, class_=AsyncSession, expire_on_commit=False
    )
    fake_openai = FakeAsyncOpenAI()

    try:
        cfg_no_create = DocIntelligenceConfig(
            database_url=f"sqlite+aiosqlite:///{db_file}",
            storage_dir=str(tmp_path / "uploads"),
            openai_api_key="test-key",
            auto_create_tables=False,
        )
        client_no_create = AsyncDocIntelligence(
            cfg_no_create,
            engine=external_engine,
            session_factory=external_session_factory,
            openai_client=fake_openai,
        )
        await client_no_create.initialize()
        with pytest.raises(Exception):
            await client_no_create.list_knowledge_bases()
        await client_no_create.close()

        async with external_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        async with AsyncDocIntelligence(
            cfg_no_create,
            engine=external_engine,
            session_factory=external_session_factory,
            openai_client=fake_openai,
        ) as client:
            kb = await client.create_knowledge_base("Shared DB KB")
            await client.upload_text(
                kb.id, "Shared database engine persistence works.", title="shared.txt"
            )
            reply = await client.chat(kb.id, "Does shared database engine work?")
            assert len(reply.sources) >= 1

        async with external_session_factory() as s:
            rows = (await s.execute(Base.metadata.tables["knowledge_bases"].select())).all()
            assert len(rows) == 1
    finally:
        await external_engine.dispose()


@pytest.mark.asyncio
async def test_custom_pluggable_vector_store(tmp_path: Path):
    class InMemoryCustomVectorStore(BaseVectorStore):
        def __init__(self) -> None:
            self.data = {}
            self.deleted_docs = []
            self.deleted_kbs = []

        async def add_embeddings(self, session, knowledge_base_id, items):
            kb_bucket = self.data.setdefault(knowledge_base_id, {})
            for chunk_id, doc_id, vec, _model in items:
                kb_bucket[chunk_id] = (doc_id, np.asarray(vec, dtype=np.float32))

        async def search(
            self,
            session,
            knowledge_base_id,
            query_embedding,
            limit=10,
            min_score=0.3,
            filters=None,
            max_per_document=None,
        ):
            kb_bucket = self.data.get(knowledge_base_id, {})
            scored = []
            for cid, (_doc_id, vec) in kb_bucket.items():
                score = VectorStore._cosine_similarity(query_embedding, vec)
                if score >= min_score:
                    scored.append((cid, score))
            scored.sort(key=lambda x: x[1], reverse=True)
            top = scored[:limit]
            if not top:
                return []
            stmt = (
                select(Chunk)
                .options(selectinload(Chunk.document))
                .filter(Chunk.id.in_([cid for cid, _ in top]))
            )
            chunk_map = {c.id: c for c in (await session.execute(stmt)).scalars().all()}
            return [
                {
                    "chunk_id": cid,
                    "text": chunk_map[cid].text,
                    "chunk_index": chunk_map[cid].chunk_index,
                    "document_id": chunk_map[cid].document_id,
                    "knowledge_base_id": knowledge_base_id,
                    "document_filename": chunk_map[cid].document.filename,
                    "similarity_score": score,
                    "metadata": chunk_map[cid].meta_data or {},
                }
                for cid, score in top
                if cid in chunk_map
            ]

        async def delete_document(self, session, knowledge_base_id, document_id):
            self.deleted_docs.append((knowledge_base_id, document_id))
            kb_bucket = self.data.get(knowledge_base_id, {})
            for cid in [k for k, (did, _) in kb_bucket.items() if did == document_id]:
                kb_bucket.pop(cid, None)

        async def delete_knowledge_base(self, session, knowledge_base_id):
            self.deleted_kbs.append(knowledge_base_id)
            self.data.pop(knowledge_base_id, None)

    custom_vs = InMemoryCustomVectorStore()
    fake_openai = FakeAsyncOpenAI()
    config = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'custom_vs.db'}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key="test-key",
    )

    async with AsyncDocIntelligence(
        config, vector_store=custom_vs, openai_client=fake_openai
    ) as client:
        kb = await client.create_knowledge_base("Custom Vector KB")
        doc = await client.upload_text(
            kb.id, "Custom vector store handles embeddings externally.", title="vs.txt"
        )
        res = await client.search(kb.id, "external vector store", min_score=0.0)
        assert res.total_found == 1

        reply = await client.chat(kb.id, "How are embeddings stored?")
        assert len(reply.sources) == 1

        await client.delete_document(doc.id, kb_id=kb.id)
        assert (kb.id, doc.id) in custom_vs.deleted_docs

        await client.delete_knowledge_base(kb.id)
        assert kb.id in custom_vs.deleted_kbs


@pytest.mark.asyncio
async def test_legacy_sqlite_schema_auto_migration(tmp_path: Path):
    db_file = tmp_path / "legacy.db"
    con = sqlite3.connect(db_file)
    con.executescript(
        """
        CREATE TABLE knowledge_bases (
            id VARCHAR(64) PRIMARY KEY NOT NULL,
            name VARCHAR(200) NOT NULL UNIQUE,
            description TEXT,
            system_prompt TEXT,
            embedding_model VARCHAR(128) NOT NULL,
            llm_model VARCHAR(128) NOT NULL,
            chunk_size INTEGER NOT NULL,
            chunk_overlap INTEGER NOT NULL,
            min_chunk_size INTEGER NOT NULL,
            chunking_strategy VARCHAR(32) NOT NULL,
            meta_data JSON,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL
        );
        CREATE TABLE agents (
            id VARCHAR(64) PRIMARY KEY NOT NULL,
            name VARCHAR(200) NOT NULL UNIQUE,
            description TEXT,
            system_prompt TEXT NOT NULL,
            llm_model VARCHAR(128),
            temperature FLOAT NOT NULL,
            max_tokens INTEGER,
            use_knowledge_base BOOLEAN NOT NULL,
            retrieval_limit INTEGER NOT NULL,
            min_similarity_score FLOAT NOT NULL,
            max_per_document INTEGER,
            default_filters JSON,
            meta_data JSON,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL
        );
        CREATE TABLE conversations (
            id VARCHAR(64) PRIMARY KEY NOT NULL,
            knowledge_base_id VARCHAR(64) NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
            title VARCHAR(255),
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            meta_data JSON
        );
        CREATE TABLE messages (
            id VARCHAR(64) PRIMARY KEY NOT NULL,
            conversation_id VARCHAR(64) NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role VARCHAR(32) NOT NULL,
            content TEXT NOT NULL,
            created_at DATETIME NOT NULL,
            meta_data JSON
        );
        INSERT INTO knowledge_bases VALUES (
            'kb-legacy-1', 'Legacy OpenAI', NULL, NULL,
            'text-embedding-3-small', 'gpt-3.5-turbo',
            2000, 200, 200, 'recursive', '{}',
            '2026-01-01 00:00:00', '2026-01-01 00:00:00'
        );
        INSERT INTO knowledge_bases VALUES (
            'kb-legacy-2', 'Legacy Gemini', NULL, NULL,
            'gemini-embedding-001', 'gemini-2.5-flash',
            2000, 200, 200, 'recursive', '{}',
            '2026-01-01 00:00:00', '2026-01-01 00:00:00'
        );
        INSERT INTO agents VALUES (
            'ag-legacy-1', 'Legacy Agent', NULL, 'Be concise.',
            'gemini-2.5-flash', 0.5, NULL, 1, 10, 0.3, 3, '{}', '{}',
            '2026-01-01 00:00:00', '2026-01-01 00:00:00'
        );
        INSERT INTO conversations VALUES (
            'conv-legacy-1', 'kb-legacy-1', 'Old Chat',
            '2026-01-01 00:00:00', '2026-01-01 00:00:00', '{}'
        );
        INSERT INTO messages VALUES (
            'msg-legacy-1', 'conv-legacy-1', 'user', 'Preserved message?',
            '2026-01-01 00:00:00', '{}'
        );
        """
    )
    con.commit()
    con.close()

    fake_openai = FakeAsyncOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{db_file}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key="test-key",
    )
    async with AsyncDocIntelligence(cfg, openai_client=fake_openai) as client:
        kbs = {kb.name: kb for kb in await client.list_knowledge_bases()}
        assert kbs["Legacy OpenAI"].embedding_provider == "openai"
        assert kbs["Legacy OpenAI"].llm_provider == "openai"
        assert kbs["Legacy Gemini"].embedding_provider == "gemini"
        assert kbs["Legacy Gemini"].llm_provider == "gemini"

        agents = await client.list_agents()
        assert len(agents) == 1
        assert agents[0].llm_provider == "gemini"

        conv = await client.get_conversation("conv-legacy-1")
        assert len(conv.messages) == 1
        assert conv.messages[0].content == "Preserved message?"

        new_kb = await client.create_knowledge_base("Fresh KB")
        assert new_kb.embedding_provider == "openai"
        reply = await client.chat_with_agent(
            agents[0].id,
            "Hello without KB!",
            llm_provider="openai",
            llm_model="gpt-3.5-turbo",
        )
        assert reply.knowledge_base_id is None


@pytest.mark.asyncio
async def test_pgvector_store_sql_and_row_mapping():
    pg_store = PgVectorStore(table_name="custom_pg_vecs")
    executed = []

    fake_chunk = Chunk(
        id="chk-1",
        document_id="doc-1",
        knowledge_base_id="kb-1",
        chunk_index=0,
        text="Pgvector native cosine match.",
        meta_data={"tier": "enterprise"},
    )

    class _FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def all(self):
            return self._rows

    class _FakePgSession:
        async def execute(self, stmt, params=None):
            sql = str(stmt)
            executed.append((sql, params))
            if "SELECT chunk_id" in sql:
                return _FakeResult([("chk-1", 0.91)])
            if "FROM chunks" in sql:
                return _FakeResult([(fake_chunk, "guide.pdf")])
            return _FakeResult([])

        async def flush(self):
            executed.append(("FLUSH", None))

    sess = _FakePgSession()
    await pg_store.ensure_schema(sess, dimension=4, create_hnsw_index=True)
    await pg_store.add_embeddings(
        sess, "kb-1", [("chk-1", "doc-1", [1.0, 0.0, 0.0, 0.0], "m")]
    )
    hits = await pg_store.search(
        sess,
        "kb-1",
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        limit=5,
        min_score=0.5,
        filters={"tier": {"$in": ["enterprise"]}},
    )
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "chk-1"
    assert hits[0]["similarity_score"] == pytest.approx(0.91)
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in s for s, _ in executed)
    assert any("USING hnsw" in s for s, _ in executed)
    assert any("ON CONFLICT (chunk_id) DO UPDATE" in s for s, _ in executed)

    await pg_store.delete_document(sess, "kb-1", "doc-1")
    await pg_store.delete_knowledge_base(sess, "kb-1")
    assert any("DELETE FROM custom_pg_vecs" in s for s, _ in executed)
