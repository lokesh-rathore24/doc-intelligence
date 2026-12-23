"""Comprehensive tests for the Document Intelligence library and FastAPI endpoints."""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import List

import docx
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
    normalize_async_database_url,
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

    kb = await client.create_knowledge_base("WizCommerce Docs")
    docs = await client.ingest_directory(kb.id, sample_dir)
    assert len(docs) >= 7
    assert all(d.status == "ready" and d.chunk_count > 0 for d in docs)

    res = await client.search(kb.id, "QuickBooks Online OAuth 2.0", limit=3)
    assert res.total_found >= 1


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
