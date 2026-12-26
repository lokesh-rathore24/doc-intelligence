"""Comprehensive tests for the Document Intelligence library and FastAPI endpoints."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import List

import docx
import httpx
import numpy as np
import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.dialects import mysql, postgresql, sqlite
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.schema import CreateTable

from app.api.dependencies import get_doc_intelligence
from app.api.routes import router
from app.main import app as main_app
from doc_intelligence import (
    AsyncDocIntelligence,
    Base,
    BaseVectorStore,
    ConfigurationError,
    ConflictError,
    Database,
    DocIntelligence,
    DocIntelligenceConfig,
    NotFoundError,
    UnsupportedFileError,
    ValidationError,
    configure_logging,
    get_logger,
    normalize_async_database_url,
    redact_database_url,
)
from doc_intelligence.db.vector_store import VectorStore
from doc_intelligence.ingestion.chunking import Chunker
from doc_intelligence.ingestion.extractors import DocumentExtractor


def _deterministic_embedding(text: str, dim: int = 32) -> List[float]:
    """Create a deterministic hashed bag-of-words unit vector for semantic testing."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    for tok in tokens:
        digest = hashlib.md5(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec.tolist()


class _FakeEmbeddingsResource:
    async def create(self, *, model: str, input):
        texts = [input] if isinstance(input, str) else list(input)
        data = [
            SimpleNamespace(index=i, embedding=_deterministic_embedding(t))
            for i, t in enumerate(texts)
        ]
        return SimpleNamespace(data=data)


class _FakeChatCompletionsResource:
    def __init__(self) -> None:
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        messages = kwargs.get("messages", [])
        last_user = messages[-1]["content"] if messages else ""

        # Support Chunker(strategy="llm")
        if "Return ONLY valid raw JSON" in last_user:
            payload = json.dumps({"chunks": ["Chunk A content", "Chunk B content"]})
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30),
            )

        reply = f"Mocked answer for: {last_user[:140]}"
        if kwargs.get("stream"):
            async def _gen():
                for part in ["Mocked ", "stream ", "answer."]:
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=part))],
                        usage=None,
                    )
                yield SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(
                        prompt_tokens=12, completion_tokens=5, total_tokens=17
                    ),
                )

            return _gen()

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
            usage=SimpleNamespace(prompt_tokens=25, completion_tokens=12, total_tokens=37),
        )


class FakeAsyncOpenAI:
    """Offline drop-in replacement for AsyncOpenAI."""

    def __init__(self) -> None:
        self.embeddings = _FakeEmbeddingsResource()
        self.chat = SimpleNamespace(completions=_FakeChatCompletionsResource())


@pytest_asyncio.fixture
async def sdk_client(tmp_path: Path):
    fake_openai = FakeAsyncOpenAI()
    config = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key="test-key",
        default_chunk_size=120,
        default_chunk_overlap=20,
        default_min_chunk_size=20,
    )
    async with AsyncDocIntelligence(config, openai_client=fake_openai) as client:
        yield client, fake_openai


@pytest_asyncio.fixture
async def api_client(tmp_path: Path):
    fake_openai = FakeAsyncOpenAI()
    config = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'api_test.db'}",
        storage_dir=str(tmp_path / "api_uploads"),
        openai_api_key="test-key",
        default_chunk_size=300,
        default_chunk_overlap=40,
        default_min_chunk_size=20,
    )
    doc_intel = AsyncDocIntelligence(config, openai_client=fake_openai)
    await doc_intel.initialize()

    test_app = FastAPI()
    test_app.include_router(router, prefix="/api/v1")
    test_app.dependency_overrides[get_doc_intelligence] = lambda: doc_intel

    try:
        transport = ASGITransport(app=test_app)
        async with AsyncClient(transport=transport, base_url="http://test") as http:
            yield http, doc_intel, fake_openai
    finally:
        await doc_intel.close()


# ------------------------------------------------------------------
# Unit & SDK Tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recursive_and_llm_chunking():
    fake_openai = FakeAsyncOpenAI()
    chunker = Chunker(
        chunk_size=80,
        chunk_overlap=15,
        min_chunk_size=10,
        strategy="recursive",
    )
    text = (
        "# Overview\n\nFirst paragraph explains authentication.\n\n"
        "Second paragraph explains order sync in detail.\n\n"
        "Third paragraph covers webhooks and retries."
    )
    chunks = await chunker.chunk_document(text, metadata={"source_file": "guide.md"})
    assert len(chunks) >= 2
    assert all(c["metadata"]["is_markdown"] is True for c in chunks)
    assert all(c["metadata"]["chunking_method"] == "recursive" for c in chunks)

    llm_chunker = Chunker(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_size=10,
        strategy="llm",
        openai_client=fake_openai,
    )
    llm_chunks = await llm_chunker.chunk_document(text)
    assert [c["text"] for c in llm_chunks] == ["Chunk A content", "Chunk B content"]


def test_vector_cosine_similarity():
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v3 = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    assert VectorStore._cosine_similarity(v1, v2) == pytest.approx(1.0, abs=1e-5)
    assert VectorStore._cosine_similarity(v1, v3) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.asyncio
async def test_knowledge_base_isolation_and_lifecycle(sdk_client):
    client, fake_openai = sdk_client

    kb_finance = await client.create_knowledge_base(
        "Finance KB",
        description="Accounting docs",
        system_prompt="You are a finance specialist.",
    )
    kb_hr = await client.create_knowledge_base("HR KB", description="HR policies")

    with pytest.raises(ConflictError):
        await client.create_knowledge_base("Finance KB")

    doc_fin = await client.upload_text(
        kb_finance.id,
        "QuickBooks OAuth tokens expire every 60 minutes and must be refreshed.",
        title="quickbooks.md",
        metadata={"team": "accounting"},
    )
    assert doc_fin.status == "ready"
    assert doc_fin.chunk_count >= 1

    # Duplicate upload in same KB deduplicates automatically
    dup_doc = await client.upload_text(
        kb_finance.id,
        "QuickBooks OAuth tokens expire every 60 minutes and must be refreshed.",
        title="quickbooks_copy.md",
    )
    assert dup_doc.deduplicated is True
    assert dup_doc.id == doc_fin.id

    await client.upload_text(
        kb_hr.id,
        "Annual paid time off policy provides twenty vacation days per year.",
        title="pto_policy.md",
    )

    # Search in Finance KB returns QuickBooks, never HR PTO policy
    fin_search = await client.search(kb_finance.id, "QuickBooks OAuth refresh")
    assert fin_search.total_found >= 1
    assert all(
        r.metadata["knowledge_base_id"] == kb_finance.id for r in fin_search.results
    )
    assert "QuickBooks" in fin_search.results[0].text

    # Search in HR KB for QuickBooks must not leak Finance KB documents
    hr_cross_search = await client.search(
        kb_hr.id, "QuickBooks OAuth tokens", min_score=0.75
    )
    assert all(
        r.metadata["knowledge_base_id"] == kb_hr.id for r in hr_cross_search.results
    )

    # Chat over Finance KB applies KB system prompt and persists history
    resp1 = await client.chat(kb_finance.id, "How do QuickBooks OAuth tokens work?")
    assert resp1.knowledge_base_id == kb_finance.id
    assert len(resp1.sources) >= 1
    assert resp1.sources[0].document_filename == "quickbooks.md"
    assert (
        fake_openai.chat.completions.calls[-1]["messages"][0]["content"]
        == "You are a finance specialist."
    )

    # Follow-up in same conversation
    resp2 = await client.chat(
        kb_finance.id,
        "What did I just ask?",
        conversation_id=resp1.conversation_id,
        use_knowledge_base=False,
    )
    assert resp2.sources == []
    conv_detail = await client.get_conversation(resp1.conversation_id, kb_id=kb_finance.id)
    assert len(conv_detail.messages) == 4

    # Deleting document removes it from storage & search
    await client.delete_document(doc_fin.id, kb_id=kb_finance.id)
    assert await client.list_documents(kb_finance.id) == []
    after_del = await client.search(kb_finance.id, "QuickBooks")
    assert after_del.total_found == 0

    # Deleting KB cascades everything
    await client.delete_knowledge_base(kb_finance.id)
    with pytest.raises(NotFoundError):
        await client.get_knowledge_base(kb_finance.id)


@pytest.mark.asyncio
async def test_metadata_filters_and_streaming(sdk_client):
    client, _ = sdk_client
    kb = await client.create_knowledge_base("Product Docs")

    doc_a = await client.upload_document(
        kb.id,
        b"Shopify GraphQL webhook retries and inventory sync.",
        filename="shopify.md",
        metadata={"category": "ecommerce"},
    )
    await client.upload_document(
        kb.id,
        b"NetSuite SuiteScript order export and inventory sync.",
        filename="netsuite.md",
        metadata={"category": "erp"},
    )

    filtered = await client.search(
        kb.id,
        "inventory sync",
        filters={"document_ids": [doc_a.id]},
        min_score=0.0,
    )
    assert filtered.total_found >= 1
    assert all(r.metadata["document_id"] == doc_a.id for r in filtered.results)

    deltas = []
    final_chunk = None
    async for chunk in client.chat_stream(kb.id, "How does Shopify inventory sync work?"):
        if chunk.delta:
            deltas.append(chunk.delta)
        if chunk.done:
            final_chunk = chunk

    assert "".join(deltas) == "Mocked stream answer."
    assert final_chunk is not None
    assert final_chunk.usage == {
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "total_tokens": 17,
    }
    assert len(final_chunk.sources or []) >= 1


def test_sync_doc_intelligence_facade(tmp_path: Path):
    fake_openai = FakeAsyncOpenAI()
    with DocIntelligence(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'sync.db'}",
        storage_dir=str(tmp_path / "sync_uploads"),
        openai_api_key="test-key",
        openai_client=fake_openai,
    ) as client:
        kb = client.create_knowledge_base("Sync KB")
        doc = client.upload_text(kb.id, "Sync client document content.", title="sync.txt")
        assert doc.status == "ready"
        res = client.chat(kb.id, "Summarize sync client document")
        assert res.conversation_id is not None
        assert len(res.sources) >= 1


@pytest.mark.asyncio
async def test_unsupported_file_rejected(sdk_client):
    client, _ = sdk_client
    kb = await client.create_knowledge_base("Strict KB")
    with pytest.raises(UnsupportedFileError):
        await client.upload_document(kb.id, b"binarydata", filename="archive.exe")


# ------------------------------------------------------------------
# FastAPI Endpoint Integration Tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fastapi_multi_kb_upload_search_and_chat(api_client):
    http, _, _ = api_client

    # Create KB
    kb_resp = await http.post(
        "/api/v1/knowledge-bases",
        json={"name": "Support Docs", "description": "Support playbook"},
    )
    assert kb_resp.status_code == 201
    kb_id = kb_resp.json()["id"]

    # List KBs
    list_kb_resp = await http.get("/api/v1/knowledge-bases")
    assert list_kb_resp.status_code == 200
    assert list_kb_resp.json()["total"] == 1

    # Upload multiple documents via multipart/form-data
    upload_resp = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files=[
            ("files", ("billing.md", b"Billing invoices are issued monthly.", "text/markdown")),
            ("files", ("sla.txt", b"Enterprise SLA guarantees 99.9 percent uptime.", "text/plain")),
        ],
        data={"metadata": json.dumps({"env": "prod"})},
    )
    assert upload_resp.status_code == 201
    upload_json = upload_resp.json()
    assert upload_json["uploaded"] == 2
    doc_ids = [d["id"] for d in upload_json["documents"]]

    # Search KB
    search_resp = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/search",
        json={"query": "Enterprise SLA uptime", "limit": 5, "min_score": 0.0},
    )
    assert search_resp.status_code == 200
    assert search_resp.json()["total_found"] >= 1

    # Chat over KB
    chat_resp = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/chat",
        json={"messages": [{"role": "user", "content": "What is our SLA uptime?"}]},
    )
    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()
    assert chat_data["knowledge_base_id"] == kb_id
    assert len(chat_data["sources"]) >= 1

    # Conversations list & detail
    convs_resp = await http.get(f"/api/v1/knowledge-bases/{kb_id}/conversations")
    assert convs_resp.status_code == 200
    assert convs_resp.json()["total"] == 1

    # Streaming SSE chat
    stream_resp = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/chat",
        json={
            "messages": [{"role": "user", "content": "Tell me about billing"}],
            "stream": True,
        },
    )
    assert stream_resp.status_code == 200
    assert "text/event-stream" in stream_resp.headers["content-type"]
    assert "Mocked " in stream_resp.text

    # Delete a document and verify
    del_doc = await http.delete(f"/api/v1/knowledge-bases/{kb_id}/documents/{doc_ids[0]}")
    assert del_doc.status_code == 200
    docs_after = await http.get(f"/api/v1/knowledge-bases/{kb_id}/documents")
    assert docs_after.json()["total"] == 1


@pytest.mark.asyncio
async def test_extractors_html_docx_and_pdf():
    extractor = DocumentExtractor()

    html_bytes = (
        b"<html><head><style>body{}</style><script>alert(1)</script></head>"
        b"<body><h1>Title</h1><p>Hello world from HTML.</p></body></html>"
    )
    html_text = extractor.extract_bytes(html_bytes, "page.html")
    assert "Title" in html_text
    assert "Hello world from HTML." in html_text
    assert "alert(1)" not in html_text

    doc = docx.Document()
    doc.add_paragraph("Contract Section 1: Confidentiality")
    buf = io.BytesIO()
    doc.save(buf)
    docx_text = extractor.extract_bytes(buf.getvalue(), "contract.docx")
    assert "Contract Section 1: Confidentiality" in docx_text

    # Minimal valid single-page PDF with text "Hello PDF World"
    minimal_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 44 >> stream\nBT /F1 12 Tf 10 100 Td (Hello PDF World) Tj ET\nendstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
        b"0000000115 00000 n \n0000000241 00000 n \n0000000335 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n405\n%%EOF\n"
    )
    pdf_text = extractor.extract_bytes(minimal_pdf, "sample.pdf")
    assert "Hello PDF World" in pdf_text


@pytest.mark.asyncio
async def test_ingest_sample_data_directory(sdk_client):
    client, _ = sdk_client
    sample_dir = Path("./sample_data")
    if not sample_dir.exists():
        pytest.skip("sample_data directory not present")

    kb = await client.create_knowledge_base("Sample Multi-Format Docs")
    docs = await client.ingest_directory(kb.id, sample_dir)
    assert len(docs) == 13
    assert all(d.status == "ready" and d.chunk_count > 0 for d in docs)

    res = await client.search(kb.id, "Northstar Cloud Enterprise SLA uptime", limit=3)
    assert res.total_found >= 1

    pdf_res = await client.search(kb.id, "Vertex Labs home office allowance", limit=3)
    assert pdf_res.total_found >= 1


@pytest.mark.asyncio
async def test_cross_kb_conversation_guard_and_sync_stream(tmp_path: Path):
    fake_openai = FakeAsyncOpenAI()
    with DocIntelligence(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'sync_stream.db'}",
        storage_dir=str(tmp_path / "sync_stream_uploads"),
        openai_api_key="test-key",
        openai_client=fake_openai,
    ) as client:
        kb1 = client.create_knowledge_base("KB One")
        kb2 = client.create_knowledge_base("KB Two")
        client.upload_text(kb1.id, "Alpha knowledge content.", title="alpha.txt")

        chunks = list(client.chat_stream(kb1.id, "Tell me about Alpha"))
        assert "".join(c.delta for c in chunks) == "Mocked stream answer."
        conv_id = chunks[-1].conversation_id

        with pytest.raises(ValidationError):
            client.chat(kb2.id, "Follow-up", conversation_id=conv_id)


@pytest.mark.asyncio
async def test_fastapi_app_health_patch_async_upload_and_delete(api_client, tmp_path: Path):
    http, _, _ = api_client

    # Health check on main app
    main_app.dependency_overrides[get_doc_intelligence] = lambda: None
    try:
        async with AsyncClient(
            transport=ASGITransport(app=main_app), base_url="http://test"
        ) as main_http:
            health = await main_http.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"
    finally:
        main_app.dependency_overrides.clear()

    kb_resp = await http.post(
        "/api/v1/knowledge-bases", json={"name": "Engineering KB"}
    )
    assert kb_resp.status_code == 201
    kb_id = kb_resp.json()["id"]

    # PATCH KB
    patch_resp = await http.patch(
        f"/api/v1/knowledge-bases/{kb_id}",
        json={"description": "Updated engineering wiki", "system_prompt": "Be concise."},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["description"] == "Updated engineering wiki"

    # Background upload (async_process=true)
    up_resp = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents?async_process=true",
        files=[("files", ("runbook.md", b"Restart workers safely via CLI.", "text/markdown"))],
    )
    assert up_resp.status_code == 201
    doc_id = up_resp.json()["documents"][0]["id"]

    # After ASGI request returns, Starlette BackgroundTasks have executed
    doc_detail = await http.get(f"/api/v1/documents/{doc_id}")
    assert doc_detail.status_code == 200
    assert doc_detail.json()["status"] == "ready"
    assert doc_detail.json()["chunk_count"] >= 1

    # Chat via /api/v1/chat alias + delete conversation + delete KB
    chat_resp = await http.post(
        "/api/v1/chat",
        json={
            "knowledge_base_id": kb_id,
            "messages": [{"role": "user", "content": "How to restart workers?"}],
        },
    )
    assert chat_resp.status_code == 200
    conv_id = chat_resp.json()["conversation_id"]

    del_conv = await http.delete(f"/api/v1/conversations/{conv_id}")
    assert del_conv.status_code == 200

    del_kb = await http.delete(f"/api/v1/knowledge-bases/{kb_id}")
    assert del_kb.status_code == 200


# ------------------------------------------------------------------
# Custom Database & Pluggable Vector Store Tests
# ------------------------------------------------------------------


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
        # auto_create_tables=False skips schema creation when tables do not exist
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

        # Pre-create schema externally (simulating Alembic), then use shared engine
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

        # External engine must still be usable after client.close()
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
            from sqlalchemy import select
            from sqlalchemy.orm import selectinload
            from doc_intelligence.db.models import Chunk

            scored = []
            for cid, (doc_id, vec) in kb_bucket.items():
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


# ------------------------------------------------------------------
# Agent Tests (System Prompt + KB Scoping)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_lifecycle_and_kb_scoping(sdk_client):
    client, fake_openai = sdk_client

    kb_legal = await client.create_knowledge_base(
        "Legal KB", system_prompt="KB default legal prompt."
    )
    kb_fin = await client.create_knowledge_base("Finance KB")

    await client.upload_text(
        kb_legal.id,
        "Mutual NDA confidentiality term lasts three years.",
        title="nda.txt",
    )
    await client.upload_text(
        kb_fin.id,
        "Quarterly revenue recognition follows ASC 606.",
        title="accounting.txt",
    )

    agent = await client.create_agent(
        "Legal Reviewer",
        system_prompt="You are a strict legal analyst. Cite contract clauses.",
        description="Reviews legal contracts",
        knowledge_base_id=kb_legal.id,
        temperature=0.2,
    )
    assert agent.knowledge_base_ids == [kb_legal.id]
    assert agent.temperature == 0.2

    with pytest.raises(ConflictError):
        await client.create_agent("Legal Reviewer", system_prompt="Duplicate")

    # Agent chats within its assigned KB using agent's system_prompt & temperature
    reply = await client.chat_with_agent(
        agent.id, "How long is the NDA confidentiality term?"
    )
    assert reply.agent_id == agent.id
    assert reply.knowledge_base_id == kb_legal.id
    assert len(reply.sources) >= 1
    assert reply.sources[0].document_filename == "nda.txt"

    last_call = fake_openai.chat.completions.calls[-1]
    assert (
        last_call["messages"][0]["content"]
        == "You are a strict legal analyst. Cite contract clauses."
    )
    assert last_call["temperature"] == 0.2

    # Unassigned KB cannot be queried by this agent
    with pytest.raises(ValidationError):
        await client.chat_with_agent(
            agent.id,
            "What about ASC 606?",
            knowledge_base_id=kb_fin.id,
        )

    # Attach second KB -> agent can query across both or scope to one
    updated = await client.assign_knowledge_base(agent.id, kb_fin.id)
    assert set(updated.knowledge_base_ids) == {kb_legal.id, kb_fin.id}
    assert len(await client.list_agents(knowledge_base_id=kb_fin.id)) == 1

    multi_reply = await client.chat_with_agent(
        agent.id, "Summarize NDA term and ASC 606 revenue rules.", min_score=0.0
    )
    assert multi_reply.knowledge_base_id is None
    assert set(multi_reply.knowledge_base_ids) == {kb_legal.id, kb_fin.id}
    assert len(multi_reply.sources) >= 2

    scoped_reply = await client.chat_with_agent(
        agent.id,
        "What does ASC 606 cover?",
        knowledge_base_id=kb_fin.id,
        min_score=0.0,
    )
    assert scoped_reply.knowledge_base_id == kb_fin.id
    assert all(s.knowledge_base_id == kb_fin.id for s in scoped_reply.sources)

    # Detach KB and check conversations survive agent deletion (agent_id=None)
    detached = await client.unassign_knowledge_base(agent.id, kb_fin.id)
    assert detached.knowledge_base_ids == [kb_legal.id]

    convs = await client.list_agent_conversations(agent.id)
    assert len(convs) == 3

    await client.delete_agent(agent.id)
    with pytest.raises(NotFoundError):
        await client.get_agent(agent.id)

    preserved_conv = await client.get_conversation(reply.conversation_id)
    assert preserved_conv.agent_id is None
    assert len(preserved_conv.messages) == 2


def test_agent_zero_kb_streaming_and_sync_facade(tmp_path: Path):
    fake_openai = FakeAsyncOpenAI()
    with DocIntelligence(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'agent_sync.db'}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key="test-key",
        openai_client=fake_openai,
    ) as client:
        kb = client.create_knowledge_base("Runbooks")
        client.upload_text(
            kb.id, "Restart service with systemctl restart worker.", title="ops.txt"
        )

        # 0-KB agent
        prompt_only_agent = client.create_agent(
            "Writing Coach",
            system_prompt="Improve clarity and grammar.",
            use_knowledge_base=False,
        )
        direct_reply = client.chat_with_agent(
            prompt_only_agent.id, "Rewrite: server go down fast."
        )
        assert direct_reply.sources == []
        assert direct_reply.knowledge_base_ids == []

        # Assign KB and update prompt, then stream synchronously
        client.assign_knowledge_base(prompt_only_agent.id, kb.id)
        client.update_agent(
            prompt_only_agent.id,
            system_prompt="You are an SRE assistant.",
            use_knowledge_base=True,
        )
        chunks = list(
            client.chat_with_agent_stream(
                prompt_only_agent.id, "How do I restart worker?"
            )
        )
        assert "".join(c.delta for c in chunks) == "Mocked stream answer."
        assert chunks[-1].agent_id == prompt_only_agent.id
        assert len(chunks[-1].sources or []) >= 1
        assert len(client.list_agent_conversations(prompt_only_agent.id)) == 2


@pytest.mark.asyncio
async def test_fastapi_agent_endpoints_and_kb_agent_chat(api_client):
    http, _, fake_openai = api_client

    kb_resp = await http.post(
        "/api/v1/knowledge-bases",
        json={"name": "API Docs", "description": "REST guides"},
    )
    assert kb_resp.status_code == 201
    kb_id = kb_resp.json()["id"]

    kb_other = await http.post(
        "/api/v1/knowledge-bases", json={"name": "Other KB"}
    )
    other_kb_id = kb_other.json()["id"]

    await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files=[("files", ("auth.md", b"Use Bearer API keys in Authorization header.", "text/markdown"))],
    )

    # Create agent attached to kb_id with custom prompt and low temperature
    ag_resp = await http.post(
        "/api/v1/agents",
        json={
            "name": "API Support Agent",
            "system_prompt": "You are an API support bot. Always mention headers.",
            "knowledge_base_id": kb_id,
            "temperature": 0.1,
        },
    )
    assert ag_resp.status_code == 201
    agent_id = ag_resp.json()["id"]
    assert ag_resp.json()["knowledge_base_ids"] == [kb_id]

    # List & get agent
    list_ag = await http.get(f"/api/v1/agents?knowledge_base_id={kb_id}")
    assert list_ag.status_code == 200
    assert list_ag.json()["total"] == 1

    get_ag = await http.get(f"/api/v1/agents/{agent_id}")
    assert get_ag.status_code == 200

    # Chat via /api/v1/agents/{agent_id}/chat (inherits agent temperature=0.1)
    ag_chat = await http.post(
        f"/api/v1/agents/{agent_id}/chat",
        json={"messages": [{"role": "user", "content": "How do I authenticate?"}]},
    )
    assert ag_chat.status_code == 200
    assert ag_chat.json()["agent_id"] == agent_id
    assert ag_chat.json()["knowledge_base_id"] == kb_id
    assert fake_openai.chat.completions.calls[-1]["temperature"] == 0.1

    # Chat via /api/v1/knowledge-bases/{kb_id}/chat with agent_id
    kb_ag_chat = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/chat",
        json={
            "agent_id": agent_id,
            "messages": [{"role": "user", "content": "Which header is used?"}],
        },
    )
    assert kb_ag_chat.status_code == 200
    assert kb_ag_chat.json()["agent_id"] == agent_id
    assert fake_openai.chat.completions.calls[-1]["temperature"] == 0.1

    # SSE stream via /api/v1/agents/{agent_id}/chat
    ag_stream = await http.post(
        f"/api/v1/agents/{agent_id}/chat",
        json={
            "messages": [{"role": "user", "content": "Stream auth guide"}],
            "stream": True,
        },
    )
    assert ag_stream.status_code == 200
    assert "text/event-stream" in ag_stream.headers["content-type"]
    assert "Mocked " in ag_stream.text

    # Unattached KB returns 400
    bad_scope = await http.post(
        f"/api/v1/agents/{agent_id}/chat",
        json={
            "knowledge_base_id": other_kb_id,
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert bad_scope.status_code == 400

    # Attach/detach KB and PATCH agent
    put_kb = await http.put(f"/api/v1/agents/{agent_id}/knowledge-bases/{other_kb_id}")
    assert put_kb.status_code == 200
    assert other_kb_id in put_kb.json()["knowledge_base_ids"]

    del_kb_link = await http.delete(
        f"/api/v1/agents/{agent_id}/knowledge-bases/{other_kb_id}"
    )
    assert del_kb_link.status_code == 200
    assert other_kb_id not in del_kb_link.json()["knowledge_base_ids"]

    patch_ag = await http.patch(
        f"/api/v1/agents/{agent_id}",
        json={"system_prompt": "Updated API bot prompt."},
    )
    assert patch_ag.status_code == 200
    assert patch_ag.json()["system_prompt"] == "Updated API bot prompt."

    convs = await http.get(f"/api/v1/agents/{agent_id}/conversations")
    assert convs.status_code == 200
    assert convs.json()["total"] == 3

    del_ag = await http.delete(f"/api/v1/agents/{agent_id}")
    assert del_ag.status_code == 200


# ------------------------------------------------------------------
# Multi-Model Provider Tests (OpenAI + Google Gemini)
# ------------------------------------------------------------------


def _build_fake_gemini_http_client(recorded_requests: list) -> httpx.AsyncClient:
    """Create an httpx.AsyncClient backed by MockTransport simulating Gemini REST API."""

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content.decode("utf-8")) if request.content else {},
            }
        )
        assert request.headers.get("x-goog-api-key") == "gemini-test-key"
        url_str = str(request.url)

        if ":batchEmbedContents" in url_str:
            req_items = recorded_requests[-1]["body"].get("requests", [])
            embeddings = []
            for item in req_items:
                parts = item.get("content", {}).get("parts", [])
                text = " ".join(p.get("text", "") for p in parts)
                embeddings.append({"values": _deterministic_embedding(text)})
            return httpx.Response(200, json={"embeddings": embeddings})

        if ":streamGenerateContent" in url_str:
            sse_chunks = [
                {
                    "candidates": [
                        {"content": {"role": "model", "parts": [{"text": "Gemini "}]}}
                    ]
                },
                {
                    "candidates": [
                        {"content": {"role": "model", "parts": [{"text": "stream reply."}]}}
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 14,
                        "candidatesTokenCount": 6,
                        "totalTokenCount": 20,
                    },
                },
            ]
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in sse_chunks)
            return httpx.Response(
                200,
                content=body.encode("utf-8"),
                headers={"content-type": "text/event-stream"},
            )

        if ":generateContent" in url_str:
            req_body = recorded_requests[-1]["body"]
            gen_cfg = req_body.get("generationConfig", {})
            if gen_cfg.get("responseMimeType") == "application/json":
                payload = {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {"chunks": ["Gemini chunk one", "Gemini chunk two"]}
                                        )
                                    }
                                ],
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 15,
                        "candidatesTokenCount": 8,
                        "totalTokenCount": 23,
                    },
                }
                return httpx.Response(200, json=payload)

            user_parts = (req_body.get("contents") or [])[-1].get("parts", [])
            user_text = " ".join(p.get("text", "") for p in user_parts)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"text": f"Gemini response for: {user_text[:100]}"}
                                ],
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 30,
                        "candidatesTokenCount": 11,
                        "totalTokenCount": 41,
                    },
                },
            )

        return httpx.Response(404, json={"error": {"message": "Unknown Gemini route"}})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_provider_config_and_model_inference(monkeypatch):
    cfg = DocIntelligenceConfig(
        default_llm_provider="gemini",
        default_embedding_provider="gemini",
    )
    assert cfg.default_llm_model == "gemini-3.5-flash-lite"
    assert cfg.default_embedding_model == "gemini-embedding-001"

    monkeypatch.setenv("GOOGLE_API_KEY", "g-key")
    monkeypatch.setenv("DEFAULT_LLM_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("DEFAULT_EMBEDDING_PROVIDER", "gemini")
    monkeypatch.delenv("DEFAULT_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    env_cfg = DocIntelligenceConfig.from_env()
    assert env_cfg.resolve_gemini_api_key() == "g-key"
    assert env_cfg.default_llm_provider == "gemini"
    assert env_cfg.default_llm_model == "gemini-2.5-pro"
    assert env_cfg.default_embedding_provider == "gemini"
    assert env_cfg.default_embedding_model == "gemini-embedding-001"


@pytest.mark.asyncio
async def test_gemini_provider_full_rag_llm_chunking_and_cross_provider(tmp_path: Path):
    gemini_calls = []
    gemini_http = _build_fake_gemini_http_client(gemini_calls)
    fake_openai = FakeAsyncOpenAI()

    config = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'multi_model.db'}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key="openai-test-key",
        gemini_api_key="gemini-test-key",
    )

    async with AsyncDocIntelligence(
        config, openai_client=fake_openai, gemini_http_client=gemini_http
    ) as client:
        # 1. Gemini KB (Gemini embeddings + Gemini LLM + Gemini LLM-based chunking)
        kb_gemini = await client.create_knowledge_base(
            "Gemini Docs",
            embedding_provider="gemini",
            llm_provider="gemini",
            chunking_strategy="llm",
        )
        assert kb_gemini.embedding_provider == "gemini"
        assert kb_gemini.embedding_model == "gemini-embedding-001"
        assert kb_gemini.llm_provider == "gemini"
        assert kb_gemini.llm_model == "gemini-3.5-flash-lite"

        doc = await client.upload_text(
            kb_gemini.id,
            "Gemini embeddings and Gemini Flash support semantic chunking.",
            title="gemini_guide.txt",
        )
        assert doc.chunk_count == 2  # From Gemini mock LLM chunker

        gemini_reply = await client.chat(
            kb_gemini.id, "How does Gemini handle chunking?", min_score=0.0
        )
        assert gemini_reply.message.content.startswith("Gemini response for:")
        assert gemini_reply.usage == {
            "prompt_tokens": 30,
            "completion_tokens": 11,
            "total_tokens": 41,
        }
        assert len(gemini_reply.sources) >= 1

        # Stream via Gemini
        deltas = []
        final_chunk = None
        async for chunk in client.chat_stream(
            kb_gemini.id, "Stream Gemini reply", min_score=0.0
        ):
            if chunk.delta:
                deltas.append(chunk.delta)
            if chunk.done:
                final_chunk = chunk
        assert "".join(deltas) == "Gemini stream reply."
        assert final_chunk is not None
        assert final_chunk.usage == {
            "prompt_tokens": 14,
            "completion_tokens": 6,
            "total_tokens": 20,
        }

        # Per-turn OpenAI override on a Gemini KB
        openai_override = await client.chat(
            kb_gemini.id,
            "Answer with OpenAI instead",
            llm_provider="openai",
            min_score=0.0,
        )
        assert openai_override.message.content.startswith("Mocked answer for:")

        # 2. OpenAI-embedded KB + Gemini Agent (cross-provider retrieval & chat)
        kb_openai = await client.create_knowledge_base(
            "OpenAI KB",
            embedding_provider="openai",
            llm_provider="openai",
        )
        await client.upload_text(
            kb_openai.id,
            "OpenAI text-embedding-3-small vectors stored locally.",
            title="openai_vec.txt",
        )
        gemini_agent = await client.create_agent(
            "Gemini Analyst",
            system_prompt="You are a Gemini analyst summarizing OpenAI-indexed docs.",
            knowledge_base_ids=[kb_openai.id, kb_gemini.id],
            llm_provider="gemini",
            llm_model="gemini-2.5-pro",
        )
        assert gemini_agent.llm_provider == "gemini"
        assert gemini_agent.llm_model == "gemini-2.5-pro"

        cross_reply = await client.chat_with_agent(
            gemini_agent.id,
            "Compare OpenAI vectors and Gemini chunking",
            min_score=0.0,
        )
        assert cross_reply.message.content.startswith("Gemini response for:")
        assert len(cross_reply.sources) >= 2
        # Confirm Gemini systemInstruction was sent
        last_gen = [c for c in gemini_calls if ":generateContent" in c["url"]][-1]
        assert (
            last_gen["body"]["systemInstruction"]["parts"][0]["text"]
            == "You are a Gemini analyst summarizing OpenAI-indexed docs."
        )
        assert "models/gemini-2.5-pro:generateContent" in last_gen["url"]


@pytest.mark.asyncio
async def test_fastapi_multi_provider_routes(tmp_path: Path):
    gemini_calls = []
    gemini_http = _build_fake_gemini_http_client(gemini_calls)
    fake_openai = FakeAsyncOpenAI()
    config = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'api_multi.db'}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key="openai-test-key",
        gemini_api_key="gemini-test-key",
    )
    doc_intel = AsyncDocIntelligence(
        config, openai_client=fake_openai, gemini_http_client=gemini_http
    )
    await doc_intel.initialize()

    test_app = FastAPI()
    test_app.include_router(router, prefix="/api/v1")
    test_app.dependency_overrides[get_doc_intelligence] = lambda: doc_intel

    try:
        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as http:
            kb_resp = await http.post(
                "/api/v1/knowledge-bases",
                json={
                    "name": "Gemini API KB",
                    "embedding_provider": "gemini",
                    "llm_provider": "gemini",
                },
            )
            assert kb_resp.status_code == 201
            kb_id = kb_resp.json()["id"]
            assert kb_resp.json()["embedding_model"] == "gemini-embedding-001"
            assert kb_resp.json()["llm_model"] == "gemini-3.5-flash-lite"

            ag_resp = await http.post(
                "/api/v1/agents",
                json={
                    "name": "Multi-Provider Agent",
                    "system_prompt": "Answer clearly.",
                    "knowledge_base_id": kb_id,
                    "llm_provider": "openai",
                    "llm_model": "gpt-4o-mini",
                },
            )
            assert ag_resp.status_code == 201
            agent_id = ag_resp.json()["id"]

            chat_resp = await http.post(
                f"/api/v1/agents/{agent_id}/chat",
                json={
                    "messages": [{"role": "user", "content": "Hello"}],
                    "llm_provider": "gemini",
                },
            )
            assert chat_resp.status_code == 200
            assert chat_resp.json()["message"]["content"].startswith(
                "Gemini response for:"
            )
    finally:
        await doc_intel.close()


def test_logging_configuration_and_redaction(monkeypatch):
    # Library root logger ships with NullHandler so host apps stay in control
    pkg_logger = logging.getLogger("doc_intelligence")
    assert any(isinstance(h, logging.NullHandler) for h in pkg_logger.handlers)

    # Credential redaction in database URLs
    assert (
        "supersecret"
        not in redact_database_url(
            "postgresql+asyncpg://alice:supersecret@db.example.com:5432/rag"
        )
    )
    redacted = redact_database_url(
        "postgresql+asyncpg://alice:supersecret@db.example.com:5432/rag"
    )
    assert "alice" in redacted and "db.example.com" in redacted
    assert (
        redact_database_url("sqlite+aiosqlite:///./local.db")
        == "sqlite+aiosqlite:///./local.db"
    )

    # Idempotent text & JSON logging onto an isolated custom logger
    stream = io.StringIO()
    test_logger_name = "doc_intelligence.test_isolated"
    log_a = configure_logging(
        level="INFO",
        log_format="json",
        stream=stream,
        logger_name=test_logger_name,
    )
    log_b = configure_logging(
        level="DEBUG",
        log_format="json",
        stream=stream,
        logger_name=test_logger_name,
    )
    assert log_a is log_b
    non_null_handlers = [
        h for h in log_a.handlers if not isinstance(h, logging.NullHandler)
    ]
    assert len(non_null_handlers) == 1

    get_logger(test_logger_name).debug("structured log test", extra={"kb_id": "kb-1"})
    payload = json.loads(stream.getvalue().strip().splitlines()[-1])
    assert payload["level"] == "DEBUG"
    assert payload["logger"] == test_logger_name
    assert payload["message"] == "structured log test"

    # Environment variable support on DocIntelligenceConfig
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("LOG_FORMAT", "json")
    cfg = DocIntelligenceConfig.from_env()
    assert cfg.log_level == "DEBUG"
    assert cfg.log_format == "json"


@pytest.mark.asyncio
async def test_pipeline_emits_logs_without_leaking_secrets(tmp_path: Path, caplog):
    secret_key = "sk-secret-do-not-log-12345"
    config = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'logged.db'}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key=secret_key,
    )
    client = AsyncDocIntelligence(config, openai_client=FakeAsyncOpenAI())

    with caplog.at_level(logging.INFO, logger="doc_intelligence"):
        await client.initialize()
        kb = await client.create_knowledge_base("Logged KB")
        await client.upload_text(kb.id, "Telemetry docs explain SLA targets.", title="telemetry.txt")
        await client.chat(kb.id, "What do telemetry docs explain?", min_score=0.0)
        await client.close()

    assert any(
        r.name.startswith("doc_intelligence") for r in caplog.records
    )
    full_log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert secret_key not in full_log_text
    assert "Logged KB" in full_log_text


@pytest.mark.asyncio
async def test_vector_store_compact_cache_lru_eviction_and_streaming_batches(
    tmp_path: Path, monkeypatch
):
    # Env parsing for DOC_INTEL_VECTOR_CACHE_MAX_KBS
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

        # Multi-batch upload (> embedding_batch_size=2 chunks)
        long_text = "\n\n".join(
            f"Paragraph {i} describes isolated memory batching for vector stores."
            for i in range(6)
        )
        doc1 = await client.upload_text(kb1.id, long_text, title="alpha.txt")
        assert doc1.chunk_count >= 3
        await client.upload_text(kb2.id, "Beta policy notes.", title="beta.txt")
        await client.upload_text(kb3.id, "Gamma architecture notes.", title="gamma.txt")

        # Search loads KB caches lazily and enforces LRU max_cached_kbs=2
        assert len(client.vector_store._kb_caches) == 0
        await client.search(kb1.id, "memory batching", min_score=0.0)
        cache1 = client.vector_store._kb_caches[kb1.id]
        assert cache1._pending == {}
        assert cache1.matrix is not None

        await client.search(kb2.id, "Beta", min_score=0.0)
        await client.search(kb3.id, "Gamma", min_score=0.0)
        assert list(client.vector_store._kb_caches.keys()) == [kb2.id, kb3.id]

        # Reloading evicted KB1 works transparently and evicts KB2
        res1 = await client.search(kb1.id, "memory batching", min_score=0.0)
        assert res1.total_found >= 1
        assert list(client.vector_store._kb_caches.keys()) == [kb3.id, kb1.id]

        # Deleting a document prunes rows directly from compacted matrix
        await client.delete_document(doc1.id, kb_id=kb1.id)
        assert client.vector_store._kb_caches[kb1.id].matrix is None

        # Conversation summaries match exact counts & previews without loading full messages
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


@pytest.mark.asyncio
async def test_schedule_document_upload_avoids_retaining_bytes_on_disk_storage(
    tmp_path: Path,
):
    fake_openai = FakeAsyncOpenAI()
    disk_cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'disk_bg.db'}",
        storage_dir=str(tmp_path / "disk_uploads"),
        openai_api_key="test-key",
    )
    async with AsyncDocIntelligence(disk_cfg, openai_client=fake_openai) as client:
        kb = await client.create_knowledge_base("Disk BG KB")
        info, buffered, should_proc = await client.schedule_document_upload(
            kb.id, b"Disk-backed background ingestion content.", filename="bg.txt"
        )
        assert should_proc is True
        assert buffered is None
        done_info = await client.process_pending_document(kb.id, info.id, buffered)
        assert done_info.status == "ready"
        assert done_info.chunk_count >= 1

    mem_cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'mem_bg.db'}",
        storage_dir=None,
        openai_api_key="test-key",
    )
    async with AsyncDocIntelligence(mem_cfg, openai_client=fake_openai) as client:
        kb = await client.create_knowledge_base("Mem BG KB")
        info, buffered, should_proc = await client.schedule_document_upload(
            kb.id, b"Memory-only background ingestion content.", filename="mem.txt"
        )
        assert should_proc is True
        assert isinstance(buffered, bytes)
        done_info = await client.process_pending_document(kb.id, info.id, buffered)
        assert done_info.status == "ready"
        assert done_info.chunk_count >= 1


@pytest.mark.asyncio
async def test_legacy_sqlite_schema_auto_migration(tmp_path: Path):
    import sqlite3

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

        # New KB creation and prompt-only Agent chat (nullable knowledge_base_id) both work
        new_kb = await client.create_knowledge_base("Fresh KB")
        assert new_kb.embedding_provider == "openai"
        reply = await client.chat_with_agent(agents[0].id, "Hello without KB!", llm_provider="openai", llm_model="gpt-3.5-turbo")
        assert reply.knowledge_base_id is None
