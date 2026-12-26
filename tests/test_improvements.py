"""Tests covering Phase 1-5 SDK hardening, extraction, retrieval, and lifecycle improvements."""

from __future__ import annotations

import asyncio
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.api.dependencies import get_doc_intelligence
from app.api.routes import router
from doc_intelligence import (
    AsyncDocIntelligence,
    DocIntelligence,
    DocIntelligenceConfig,
    ProviderError,
    ValidationError,
)
from doc_intelligence.db.models import Conversation, Embedding, Message
from doc_intelligence.db.vector_store import VectorStore, _VEC_MAGIC
from tests.test_rag_pipeline import FakeAsyncOpenAI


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

        # Verify stored embedding uses VEC1 binary format, not pickle
        async with client.database.session() as session:
            emb = (await session.execute(select(Embedding))).scalar_one()
            assert bytes(emb.embedding_vector).startswith(_VEC_MAGIC)
            # Overwrite with legacy pickle payload to test guard & migration
            emb.embedding_vector = pickle.dumps(np.ones(32, dtype=np.float32))

        client.vector_store.clear_cache()
        with pytest.raises(ValidationError, match="Legacy pickled embedding"):
            await client.search(kb.id, "Safe binary", min_score=0.0)

        converted = await client.migrate_legacy_vectors(kb.id)
        assert converted == 1
        res = await client.search(kb.id, "Safe binary", min_score=0.0)
        assert res.total_found == 1


@pytest.mark.asyncio
async def test_streaming_failure_does_not_persist_orphan_user_turn(tmp_path: Path):
    class FailingStreamOpenAI(FakeAsyncOpenAI):
        def __init__(self) -> None:
            super().__init__()
            original_chat = self.chat.completions

            class _FailCompletions:
                async def create(self, **kwargs):
                    if kwargs.get("stream"):
                        async def _boom():
                            yield SimpleNamespace(
                                choices=[SimpleNamespace(delta=SimpleNamespace(content="Partial "))],
                                usage=None,
                            )
                            raise RuntimeError("Upstream stream dropped")

                        return _boom()
                    return await original_chat.create(**kwargs)

            self.chat = SimpleNamespace(completions=_FailCompletions())

    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'stream_tx.db'}",
        storage_dir=None,
        openai_api_key="test-key",
    )
    async with AsyncDocIntelligence(cfg, openai_client=FailingStreamOpenAI()) as client:
        kb = await client.create_knowledge_base("Stream TX KB")
        await client.upload_text(kb.id, "Atomic streaming turns.", title="tx.txt")

        with pytest.raises(RuntimeError, match="Upstream stream dropped"):
            async for _chunk in client.chat_stream(kb.id, "Will this persist?"):
                pass

        assert await client.list_conversations(kb.id) == []
        async with client.database.session() as session:
            assert (await session.execute(select(Conversation))).scalars().all() == []
            assert (await session.execute(select(Message))).scalars().all() == []


@pytest.mark.asyncio
async def test_kb_validation_and_sync_early_stream_cancel(tmp_path: Path):
    fake_openai = FakeAsyncOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'val.db'}",
        storage_dir=None,
        openai_api_key="test-key",
    )
    async with AsyncDocIntelligence(cfg, openai_client=fake_openai) as client:
        with pytest.raises(ValidationError):
            await client.create_knowledge_base("   ")
        kb = await client.create_knowledge_base("Valid KB", chunk_size=100, chunk_overlap=20)
        with pytest.raises(ValidationError):
            await client.update_knowledge_base(kb.id, chunk_overlap=150)
        with pytest.raises(ValidationError):
            await client.update_knowledge_base(kb.id, name="  ")
        reloaded = await client.get_knowledge_base(kb.id)
        assert reloaded.chunk_overlap == 20
        assert reloaded.name == "Valid KB"

    # Sync early stream break should not crash or persist half-stream
    with DocIntelligence(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'sync_cancel.db'}",
        storage_dir=None,
        openai_api_key="test-key",
        openai_client=fake_openai,
    ) as sync_client:
        kb = sync_client.create_knowledge_base("Sync Cancel KB")
        sync_client.upload_text(kb.id, "Cancel test content.", title="c.txt")
        it = sync_client.chat_stream(kb.id, "Stream cancel test")
        first = next(it)
        assert first.delta
        it.close()


@pytest.mark.asyncio
async def test_api_upload_limit_and_api_key_auth(tmp_path: Path, monkeypatch):
    fake_openai = FakeAsyncOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'sec_api.db'}",
        storage_dir=None,
        openai_api_key="test-key",
        max_upload_bytes=20,
    )
    doc_intel = AsyncDocIntelligence(cfg, openai_client=fake_openai)
    await doc_intel.initialize()

    test_app = FastAPI()
    test_app.include_router(router, prefix="/api/v1")
    test_app.dependency_overrides[get_doc_intelligence] = lambda: doc_intel
    monkeypatch.setenv("DOC_INTEL_API_KEY", "secret-token")

    try:
        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as http:
            unauth = await http.get("/api/v1/knowledge-bases")
            assert unauth.status_code == 401

            headers = {"X-API-Key": "secret-token"}
            kb_resp = await http.post(
                "/api/v1/knowledge-bases", json={"name": "Auth KB"}, headers=headers
            )
            assert kb_resp.status_code == 201
            kb_id = kb_resp.json()["id"]

            too_big = await http.post(
                f"/api/v1/knowledge-bases/{kb_id}/documents",
                headers=headers,
                files=[("files", ("big.txt", b"X" * 50, "text/plain"))],
            )
            assert too_big.status_code == 413
    finally:
        monkeypatch.delenv("DOC_INTEL_API_KEY", raising=False)
        await doc_intel.close()


# ------------------------------------------------------------------
# Phase 2: Providers & Typed SDK Tests
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_custom_provider_registry_and_ollama_config(tmp_path: Path):
    import inspect
    from doc_intelligence import BaseModelProvider, ProviderRegistry

    class CustomEchoProvider(BaseModelProvider):
        provider_name = "custom_echo"
        default_llm_model = "echo-v1"
        default_embedding_model = "echo-emb-v1"

        async def embed(self, texts, model, *, dimensions=None):
            dim = dimensions or 8
            return [[1.0] * dim for _ in texts]

        async def chat_complete(self, *, model, messages, temperature=0.7, max_tokens=None, json_mode=False, response_schema=None):
            return f"echo({model}): {messages[-1]['content'][:40]}", {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}

        async def chat_stream(self, *, model, messages, temperature=0.7, max_tokens=None):
            yield "echo-stream", {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}

    registry = ProviderRegistry(default_llm_provider="custom_echo", default_embedding_provider="custom_echo")
    registry.register("custom_echo", CustomEchoProvider())

    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'custom_prov.db'}",
        storage_dir=None,
        default_llm_provider="custom_echo",
        default_embedding_provider="custom_echo",
    )
    async with AsyncDocIntelligence(cfg, provider_registry=registry) as client:
        kb = await client.create_knowledge_base("Custom Provider KB")
        assert kb.llm_provider == "custom_echo"
        assert kb.llm_model == "echo-v1"
        assert kb.embedding_model == "echo-emb-v1"
        await client.upload_text(kb.id, "Custom provider embeddings.", title="cp.txt")
        reply = await client.chat(kb.id, "Hello custom", min_score=0.0)
        assert reply.message.content.startswith("echo(echo-v1):")

    ollama_cfg = DocIntelligenceConfig.for_ollama(llm_model="qwen2.5", embedding_model="bge-m3")
    assert ollama_cfg.openai_base_url == "http://localhost:11434/v1"
    assert ollama_cfg.openai_api_key == "ollama"
    assert ollama_cfg.default_llm_model == "qwen2.5"

    # Sync DocIntelligence methods expose explicit typed parameters (no bare **kwargs)
    sig = inspect.signature(DocIntelligence.create_knowledge_base)
    assert "embedding_provider" in sig.parameters
    assert "chunk_size" in sig.parameters


@pytest.mark.asyncio
async def test_gemini_batch_limit_safety_block_and_anthropic_and_openai_reasoning(tmp_path: Path):
    import httpx
    import json
    from doc_intelligence.providers import AnthropicProvider, GeminiProvider, OpenAIProvider

    # 1. Gemini >100 embedding chunking & SAFETY block handling
    embed_batches = []

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if ":batchEmbedContents" in str(request.url):
            reqs = body["requests"]
            embed_batches.append(len(reqs))
            return httpx.Response(200, json={"embeddings": [{"values": [0.1, 0.2]} for _ in reqs]})
        if ":generateContent" in str(request.url):
            return httpx.Response(
                200,
                json={"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]},
            )
        return httpx.Response(404)

    gem = GeminiProvider(
        api_key="g-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(gemini_handler)),
    )
    vecs = await gem.embed([f"text-{i}" for i in range(150)], "gemini-embedding-001", dimensions=2)
    assert len(vecs) == 150
    assert embed_batches == [100, 50]
    with pytest.raises(ProviderError, match="SAFETY"):
        await gem.chat_complete(model="gemini-3.5-flash-lite", messages=[{"role": "user", "content": "x"}])
    await gem.close()

    # 2. Anthropic provider
    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messages"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                events = [
                    {"type": "message_start", "message": {"usage": {"input_tokens": 9}}},
                    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Claude "}},
                    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "reply"}},
                    {"type": "message_delta", "usage": {"output_tokens": 4}},
                ]
                payload = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
                return httpx.Response(200, content=payload.encode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "Claude sync reply"}],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            )
        return httpx.Response(404)

    ant_http = httpx.AsyncClient(transport=httpx.MockTransport(anthropic_handler))
    fake_openai = FakeAsyncOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'ant.db'}",
        storage_dir=None,
        openai_api_key="ok",
        anthropic_api_key="ak",
    )
    async with AsyncDocIntelligence(cfg, openai_client=fake_openai, anthropic_http_client=ant_http) as client:
        kb = await client.create_knowledge_base("Anthropic KB", llm_provider="anthropic")
        assert kb.llm_model == "claude-sonnet-4-20250514"
        await client.upload_text(kb.id, "Claude answers over OpenAI embeddings.", title="ant.txt")
        r = await client.chat(kb.id, "Who answers?", min_score=0.0)
        assert r.message.content == "Claude sync reply"
        parts = []
        async for chunk in client.chat_stream(kb.id, "Stream?", min_score=0.0):
            if chunk.delta:
                parts.append(chunk.delta)
        assert "".join(parts) == "Claude reply"

    # 3. OpenAI reasoning model omits temperature & uses max_completion_tokens
    oai = OpenAIProvider(client=fake_openai)
    await oai.chat_complete(
        model="o3-mini",
        messages=[{"role": "user", "content": "Reason"}],
        temperature=0.2,
        max_tokens=256,
        json_mode=True,
    )
    last_kwargs = fake_openai.chat.completions.calls[-1]
    assert "temperature" not in last_kwargs
    assert last_kwargs["max_completion_tokens"] == 256
    assert last_kwargs["response_format"] == {"type": "json_object"}


# ------------------------------------------------------------------
# Phase 3: Layout Extraction, Tables, Vision, and Structured Output
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_structured_extraction_csv_html_markdown_and_pdf_provenance(tmp_path: Path):
    from pydantic import BaseModel
    from doc_intelligence.ingestion.extractors import DocumentExtractor

    extractor = DocumentExtractor()

    # HTML preserves headings and tables
    html_bytes = (
        b"<html><body><h1>Billing Policy</h1><p>Net 30 terms apply.</p>"
        b"<table><tr><th>Plan</th><th>Price</th></tr><tr><td>Pro</td><td>$49</td></tr></table>"
        b"</body></html>"
    )
    html_doc = extractor.extract_document_bytes(html_bytes, "billing.html")
    assert any(b.block_type == "table" and "| Pro | $49 |" in b.text for b in html_doc.blocks)
    assert any(b.section_path == "Billing Policy" for b in html_doc.blocks)

    # CSV repeats column headers per batch block
    csv_rows = ["sku,price"] + [f"ITEM-{i},{i * 10}" for i in range(1, 26)]
    csv_doc = extractor.extract_document_bytes("\n".join(csv_rows).encode("utf-8"), "catalog.csv")
    assert len(csv_doc.blocks) == 2
    assert all("| sku | price |" in b.text for b in csv_doc.blocks)

    # Multi-page PDF preserves page_number provenance into chunks & SourceCitation
    pdf_2pages = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 48 >> stream\nBT /F1 12 Tf 10 100 Td (Alpha Page One Clause) Tj ET\nendstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"6 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
        b"/Contents 7 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"7 0 obj << /Length 48 >> stream\nBT /F1 12 Tf 10 100 Td (Beta Page Two Clause) Tj ET\nendstream endobj\n"
        b"xref\n0 8\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
        b"0000000121 00000 n \n0000000247 00000 n \n0000000345 00000 n \n"
        b"0000000415 00000 n \n0000000541 00000 n \n"
        b"trailer << /Size 8 /Root 1 0 R >>\nstartxref\n639\n%%EOF\n"
    )

    class InvoiceSummary(BaseModel):
        vendor: str
        total_usd: float
        line_items: list[str]

    class StructuredFakeOpenAI(FakeAsyncOpenAI):
        def __init__(self) -> None:
            super().__init__()
            base_chat = self.chat.completions

            class _StructuredChat:
                async def create(self, **kwargs):
                    msgs = kwargs.get("messages") or []
                    last = msgs[-1]["content"] if msgs else ""
                    if isinstance(last, str) and "Target JSON Schema:" in last:
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content='{"vendor": "Acme Corp", "total_usd": 499.0, "line_items": ["Cloud Plan"]}'
                                    )
                                )
                            ],
                            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                        )
                    if isinstance(last, str) and "key_topics" in last:
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content='{"summary": "Two-page policy.", "document_type": "policy", "language": "en", "key_topics": ["alpha", "beta"]}'
                                    )
                                )
                            ],
                            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                        )
                    if isinstance(last, list):
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(content="Vision extracted receipt total $49")
                                )
                            ],
                            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                        )
                    return await base_chat.create(**kwargs)

            self.chat = SimpleNamespace(completions=_StructuredChat())

    fake_oai = StructuredFakeOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'phase3.db'}",
        storage_dir=None,
        openai_api_key="ok",
        default_chunk_size=30,
        default_chunk_overlap=5,
        default_min_chunk_size=5,
    )
    async with AsyncDocIntelligence(cfg, openai_client=fake_oai) as client:
        kb = await client.create_knowledge_base("Phase3 KB")
        pdf_doc = await client.upload_document(kb.id, pdf_2pages, filename="twopage.pdf")
        assert pdf_doc.metadata.get("page_count") == 2

        reply = await client.chat(kb.id, "Beta Page Two Clause", min_score=0.0)
        assert any(s.page_number in (1, 2) for s in reply.sources)

        extracted = await client.extract_structured(
            b"Invoice from Acme Corp for Cloud Plan totaling $499.00",
            InvoiceSummary,
            filename="invoice.txt",
        )
        assert extracted.vendor == "Acme Corp"
        assert extracted.total_usd == 499.0

        summary = await client.summarize_document(pdf_doc.id, kb_id=kb.id)
        assert summary.document_type == "policy"
        assert "alpha" in summary.key_topics

        # Vision extraction for PNG image
        from PIL import Image
        import io as _io

        img_buf = _io.BytesIO()
        Image.new("RGB", (20, 20), color="white").save(img_buf, format="PNG")
        img_doc = await client.upload_document(
            kb.id, img_buf.getvalue(), filename="receipt.png", vision_extraction=True
        )
        assert img_doc.status == "ready"
        img_hits = await client.search(
            kb.id, "receipt total", filters={"document_id": img_doc.id}, min_score=0.0
        )
        img_hits_sorted = sorted(
            img_hits.results, key=lambda r: r.metadata.get("chunk_index", 0)
        )
        combined_img = " ".join(r.text for r in img_hits_sorted)
        assert "Vision extracted receipt" in combined_img
        assert "$49" in combined_img


# ------------------------------------------------------------------
# Phase 4: Hybrid BM25+Vector Search, Reranking, Neighbors, Query Rewrite
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hybrid_search_metadata_operators_reranker_neighbors_and_query_rewrite(
    tmp_path: Path,
):
    from doc_intelligence import LexicalOverlapReranker

    class RewriteFakeOpenAI(FakeAsyncOpenAI):
        def __init__(self) -> None:
            super().__init__()
            self.rewrites = []
            base_chat = self.chat.completions

            class _RewriteChat:
                async def create(_, **kwargs):
                    msgs = kwargs.get("messages") or []
                    sys_msg = msgs[0]["content"] if msgs else ""
                    if "standalone search query" in sys_msg:
                        rewritten = "Acme Enterprise SLA uptime target"
                        self.rewrites.append(rewritten)
                        return SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content=rewritten))],
                            usage=SimpleNamespace(prompt_tokens=8, completion_tokens=4, total_tokens=12),
                        )
                    return await base_chat.create(**kwargs)

            self.chat = SimpleNamespace(completions=_RewriteChat())

    fake_oai = RewriteFakeOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'phase4.db'}",
        storage_dir=None,
        openai_api_key="ok",
        default_chunk_size=70,
        default_chunk_overlap=0,
        default_min_chunk_size=10,
        max_context_tokens=500,
    )
    async with AsyncDocIntelligence(
        cfg, openai_client=fake_oai, reranker=LexicalOverlapReranker()
    ) as client:
        kb = await client.create_knowledge_base("Phase4 KB")
        await client.upload_text(
            kb.id,
            "Section 1 intro.\n\nError code ERR-9942-XYZ indicates upstream gateway timeout.\n\nSection 3 conclusion.",
            title="errors.txt",
            metadata={"priority": 10, "service": "gateway-api"},
        )
        await client.upload_text(
            kb.id,
            "Acme Enterprise SLA guarantees 99.99% monthly uptime.",
            title="sla.txt",
            metadata={"priority": 2, "service": "billing"},
        )

        # 1. Exact keyword & hybrid match finds ERR-9942-XYZ with operator filters
        kw_hits = await client.search(
            kb.id,
            "ERR-9942-XYZ",
            search_mode="hybrid",
            filters={
                "priority": {"$gte": 5, "$in": [5, 10]},
                "service": {"$contains": "gateway", "$nin": ["billing", "legacy"]},
            },
            min_score=0.2,
        )
        assert kw_hits.total_found >= 1
        assert "ERR-9942-XYZ" in kw_hits.results[0].text

        # Operator mismatch excludes all docs
        empty_hits = await client.search(
            kb.id,
            "ERR-9942-XYZ",
            search_mode="keyword",
            filters={"priority": {"$lte": 1}},
            min_score=0.0,
        )
        assert empty_hits.total_found == 0

        # 2. Neighbor expansion stitches adjacent chunks
        neighbor_hits = await client.search(
            kb.id,
            "ERR-9942-XYZ",
            search_mode="keyword",
            expand_neighbors=1,
            limit=1,
            min_score=0.0,
        )
        assert neighbor_hits.total_found == 1
        assert "Section 1 intro" in neighbor_hits.results[0].text
        assert "Section 3 conclusion" in neighbor_hits.results[0].text

        # 3. Conversational query rewriting on turn 2
        turn1 = await client.chat(kb.id, "Tell me about Acme Enterprise SLA.", min_score=0.0)
        turn2 = await client.chat(
            kb.id,
            "What uptime does it guarantee?",
            conversation_id=turn1.conversation_id,
            rewrite_query=True,
            min_score=0.0,
        )
        assert fake_oai.rewrites == ["Acme Enterprise SLA uptime target"]
        assert len(turn2.sources) >= 1


# ------------------------------------------------------------------
# Phase 5: Lifecycle, Reindexing, Pagination, Backends, Agentic & Eval
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reprocess_reindex_concurrent_ingest_and_pagination(tmp_path: Path):
    fake_oai = FakeAsyncOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'phase5_life.db'}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key="ok",
        default_chunk_size=120,
        default_chunk_overlap=20,
        default_min_chunk_size=10,
    )
    doc_dir = tmp_path / "batch_docs"
    doc_dir.mkdir()
    (doc_dir / "a.txt").write_text("First document body. " * 10, encoding="utf-8")
    (doc_dir / "b.txt").write_text("Second document body. " * 10, encoding="utf-8")
    (doc_dir / "bad.html").write_text("<html><script>x</script></html>", encoding="utf-8")

    async with AsyncDocIntelligence(cfg, openai_client=fake_oai) as client:
        kb1 = await client.create_knowledge_base("KB-1")
        kb2 = await client.create_knowledge_base("KB-2")
        kb3 = await client.create_knowledge_base("KB-3")

        # Pagination on KBs
        page1 = await client.list_knowledge_bases(limit=2, offset=0)
        page2 = await client.list_knowledge_bases(limit=2, offset=2)
        assert len(page1) == 2
        assert len(page2) == 1

        # Concurrent ingest with on_error='skip' skips empty HTML cleanly
        ingested = await client.ingest_directory(
            kb1.id, doc_dir, max_concurrency=3, on_error="skip"
        )
        assert len(ingested) == 2
        assert all(d.status == "ready" for d in ingested)

        # Update chunk_size smaller and reindex -> chunk count increases
        old_chunks = sum(d.chunk_count for d in ingested)
        await client.update_knowledge_base(kb1.id, chunk_size=50, chunk_overlap=0, min_chunk_size=10)
        reindexed = await client.reindex_knowledge_base(kb1.id)
        new_chunks = sum(d.chunk_count for d in reindexed)
        assert new_chunks > old_chunks

        # Document pagination & status filter
        ready_page = await client.list_documents(kb1.id, status="ready", limit=1, offset=0)
        assert len(ready_page) == 1
        assert await client.list_documents(kb1.id, status="failed") != []  # bad.html recorded failed

        # Clean retry_failed skips bad.html or fails cleanly? Test retry on a temporarily fixed file
        failed_docs = await client.list_documents(kb1.id, status="failed")
        Path(failed_docs[0].file_path).write_text("<html><p>Recovered page content</p></html>", encoding="utf-8")
        retried = await client.retry_failed_documents(kb1.id)
        assert len(retried) == 1
        assert retried[0].status == "ready"

        # Agent + Conversation pagination
        await client.create_agent("Ag1", system_prompt="p1", knowledge_base_id=kb1.id)
        await client.create_agent("Ag2", system_prompt="p2", knowledge_base_id=kb2.id)
        assert len(await client.list_agents(limit=1, offset=1)) == 1


@pytest.mark.asyncio
async def test_agentic_rag_callbacks_evaluation_and_qdrant_adapter(tmp_path: Path):
    import json
    import httpx
    from doc_intelligence import CallbackHandler, EvalCase, QdrantVectorStore

    events = []

    class RecordingCallbacks(CallbackHandler):
        def on_retrieval_start(self, *, kb_ids, query, search_mode):
            events.append(("retrieval_start", search_mode))

        def on_retrieval_end(self, *, kb_ids, query, result_count, latency_ms):
            events.append(("retrieval_end", result_count))

        def on_llm_start(self, *, provider, model, message_count):
            events.append(("llm_start", provider))

        def on_llm_end(self, *, provider, model, usage, latency_ms):
            events.append(("llm_end", latency_ms >= 0.0))

        def on_ingestion_end(self, *, kb_id, document_id, filename, chunk_count, status):
            events.append(("ingestion_end", filename, status))

    class AgenticFakeOpenAI(FakeAsyncOpenAI):
        def __init__(self) -> None:
            super().__init__()
            self.tool_round = 0
            base_chat = self.chat.completions

            class _AgenticChat:
                async def create(_, **kwargs):
                    msgs = kwargs.get("messages") or []
                    sys_msg = msgs[0]["content"] if msgs else ""
                    if "faithfulness judge" in sys_msg:
                        return SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content='{"score": 0.95}'))],
                            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3, total_tokens=8),
                        )
                    if kwargs.get("tools"):
                        self.tool_round += 1
                        if self.tool_round % 2 == 1:
                            return SimpleNamespace(
                                choices=[
                                    SimpleNamespace(
                                        message=SimpleNamespace(
                                            content="",
                                            tool_calls=[
                                                SimpleNamespace(
                                                    id="call_1",
                                                    function=SimpleNamespace(
                                                        name="search_knowledge_base",
                                                        arguments=json.dumps({"query": "PTO vacation policy", "limit": 2}),
                                                    ),
                                                )
                                            ],
                                        )
                                    )
                                ],
                                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                            )
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content="Employees receive 20 PTO days per year.",
                                        tool_calls=[],
                                    )
                                )
                            ],
                            usage=SimpleNamespace(prompt_tokens=15, completion_tokens=8, total_tokens=23),
                        )
                    return await base_chat.create(**kwargs)

            self.chat = SimpleNamespace(completions=_AgenticChat())

    # Test QdrantVectorStore offline with MockTransport
    qdrant_points = {}

    def qdrant_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        if path.endswith("/points") and request.method == "PUT":
            for pt in body.get("points", []):
                qdrant_points[pt["id"]] = pt
            return httpx.Response(200, json={"status": "ok"})
        if path.endswith("/points/search"):
            hits = [
                {"id": pid, "score": 0.92, "payload": pt["payload"]}
                for pid, pt in qdrant_points.items()
            ]
            return httpx.Response(200, json={"result": hits[: body.get("limit", 10)]})
        if path.endswith("/points/delete"):
            qdrant_points.clear()
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"status": "ok"})

    qdrant_vs = QdrantVectorStore(
        url="http://qdrant.local:6333",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(qdrant_handler)),
    )
    fake_oai = AgenticFakeOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'phase5_ag.db'}",
        storage_dir=None,
        openai_api_key="ok",
    )
    async with AsyncDocIntelligence(
        cfg, openai_client=fake_oai, vector_store=qdrant_vs, callback_handler=RecordingCallbacks()
    ) as client:
        kb = await client.create_knowledge_base("HR Policies")
        doc = await client.upload_text(
            kb.id, "Vertex employees receive 20 PTO vacation days per year.", title="pto.txt"
        )
        assert len(qdrant_points) >= 1

        ag = await client.create_agent(
            "HR Agent", system_prompt="Answer HR questions accurately.", knowledge_base_id=kb.id
        )
        ag_reply = await client.chat_with_agent(
            ag.id, "How many PTO days?", agentic=True, max_agent_steps=3
        )
        assert "20 PTO days" in ag_reply.message.content
        assert ag_reply.usage["total_tokens"] == 38
        assert len(ag_reply.sources) >= 1
        assert ag_reply.latency_ms and "total_ms" in ag_reply.latency_ms

        # Agentic streaming yields tool-assisted content & final payload
        stream_chunks = []
        stream_done = None
        async for ev in client.chat_with_agent_stream(
            ag.id, "How many PTO days?", agentic=True, max_agent_steps=3
        ):
            if ev.delta:
                stream_chunks.append(ev.delta)
            if ev.done:
                stream_done = ev
        assert "20 PTO days" in "".join(stream_chunks)
        assert stream_done is not None and len(stream_done.sources or []) >= 1

        # Standard chat triggers callbacks & latency_ms
        std_reply = await client.chat(kb.id, "Summarize PTO", min_score=0.0)
        assert std_reply.latency_ms and "retrieval_ms" in std_reply.latency_ms
        assert any(e[0] == "ingestion_end" and e[1] == "pto.txt" for e in events)
        assert any(e[0] == "retrieval_start" for e in events)
        assert any(e[0] == "llm_end" for e in events)

        # Evaluation benchmark
        report = await client.evaluate(
            kb.id,
            [
                EvalCase(
                    query="How many PTO days?",
                    expected_document_ids=[doc.id],
                    expected_filenames=["pto.txt"],
                )
            ],
            limit=3,
            min_score=0.0,
            evaluate_answers=True,
        )
        assert report.mean_recall_at_k == 1.0
        assert report.mean_mrr == 1.0
        assert report.mean_faithfulness == pytest.approx(0.95)


@pytest.mark.asyncio
async def test_fastapi_lifecycle_extract_summarize_and_cli(tmp_path: Path, capsys):
    from doc_intelligence.cli import main as cli_main

    fake_oai = FakeAsyncOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'api_life.db'}",
        storage_dir=str(tmp_path / "api_uploads"),
        openai_api_key="ok",
        default_chunk_size=120,
        default_chunk_overlap=20,
        default_min_chunk_size=10,
    )

    class ExtractFakeOpenAI(FakeAsyncOpenAI):
        def __init__(self) -> None:
            super().__init__()
            base_chat = self.chat.completions

            class _Chat:
                async def create(_, **kwargs):
                    last = (kwargs.get("messages") or [])[-1]["content"]
                    if "key_topics" in last:
                        return SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content='{"summary": "API summary.", "document_type": "runbook", "language": "en", "key_topics": ["ops"]}'))],
                            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3, total_tokens=8),
                        )
                    if "Extract JSON matching" in last or "Target JSON Schema" in last:
                        return SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content='{"service": "payments", "uptime": "99.9%"}'))],
                            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3, total_tokens=8),
                        )
                    return await base_chat.create(**kwargs)

            self.chat = SimpleNamespace(completions=_Chat())

    doc_intel = AsyncDocIntelligence(cfg, openai_client=ExtractFakeOpenAI())
    await doc_intel.initialize()
    test_app = FastAPI()
    test_app.include_router(router, prefix="/api/v1")
    test_app.dependency_overrides[get_doc_intelligence] = lambda: doc_intel

    try:
        async with AsyncClient(
            transport=ASGITransport(app=test_app), base_url="http://test"
        ) as http:
            kb_resp = await http.post("/api/v1/knowledge-bases", json={"name": "Ops KB"})
            kb_id = kb_resp.json()["id"]
            up_resp = await http.post(
                f"/api/v1/knowledge-bases/{kb_id}/documents",
                files=[("files", ("sla.md", b"Payments service guarantees 99.9% uptime. " * 6, "text/markdown"))],
            )
            doc_id = up_resp.json()["documents"][0]["id"]

            sum_resp = await http.post(f"/api/v1/knowledge-bases/{kb_id}/documents/{doc_id}/summarize")
            assert sum_resp.status_code == 200
            assert sum_resp.json()["document_type"] == "runbook"

            ext_resp = await http.post(
                "/api/v1/documents/extract",
                json={
                    "document_id": doc_id,
                    "json_schema": {
                        "type": "object",
                        "properties": {"service": {"type": "string"}, "uptime": {"type": "string"}},
                    },
                },
            )
            assert ext_resp.status_code == 200
            assert ext_resp.json()["data"]["service"] == "payments"

            reproc_resp = await http.post(
                f"/api/v1/knowledge-bases/{kb_id}/documents/{doc_id}/reprocess"
            )
            assert reproc_resp.status_code == 200

            reindex_resp = await http.post(f"/api/v1/knowledge-bases/{kb_id}/reindex")
            assert reindex_resp.status_code == 200

            list_page = await http.get(f"/api/v1/knowledge-bases/{kb_id}/documents?limit=1&offset=0&status=ready")
            assert list_page.status_code == 200
            assert list_page.json()["total"] == 1
    finally:
        await doc_intel.close()

    # CLI smoke test (preserve doc_intelligence logger settings across in-process run)
    import logging

    pkg_logger = logging.getLogger("doc_intelligence")
    prev_level = pkg_logger.level
    prev_propagate = pkg_logger.propagate
    prev_handlers = list(pkg_logger.handlers)
    try:
        rc = cli_main(
            ["--db-url", f"sqlite+aiosqlite:///{tmp_path / 'cli.db'}", "migrate-vectors"]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert '"converted": 0' in out
    finally:
        pkg_logger.handlers[:] = prev_handlers
        pkg_logger.setLevel(prev_level)
        pkg_logger.propagate = prev_propagate


@pytest.mark.asyncio
async def test_pgvector_store_sql_and_row_mapping():
    import numpy as np
    from doc_intelligence import PgVectorStore
    from doc_intelligence.db.models import Chunk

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
    await pg_store.add_embeddings(sess, "kb-1", [("chk-1", "doc-1", [1.0, 0.0, 0.0, 0.0], "m")])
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


@pytest.mark.asyncio
async def test_review_hardening_security_providers_rag_and_api(
    tmp_path: Path, monkeypatch, capsys
):
    import json as _json
    import logging

    import httpx

    from app.api.dependencies import verify_api_key
    from app.main import _cors_settings
    from doc_intelligence import (
        DEFAULT_LLM_MODELS,
        AnthropicProvider,
        GeminiProvider,
        OpenAIProvider,
        ProviderRegistry,
    )
    from doc_intelligence.cli import main as cli_main
    from doc_intelligence.db.backends import _format_pgvector_literal
    from doc_intelligence.db.vector_store import _deserialize_vector, _normalize_vector
    from doc_intelligence.providers import infer_provider_from_model
    from doc_intelligence.rag.agent_runner import _strip_tool_messages_for_synthesis

    # 1. Legacy Protocol 0/1 pickle divisible by 4 is still rejected when allow_legacy_pickle=False
    for proto in (0, 1):
        payload = next(
            b
            for k in range(1, 12)
            for b in [pickle.dumps([float(10**k), 2.0], protocol=proto)]
            if len(b) % 4 == 0
        )
        with pytest.raises(ValidationError):
            _deserialize_vector(payload, allow_legacy_pickle=False)
        decoded = _deserialize_vector(payload, allow_legacy_pickle=True)
        assert decoded is not None and decoded.shape == (2,)

    # NaN embeddings flagged invalid by _normalize_vector and rejected by _format_pgvector_literal
    assert _normalize_vector(np.array([float("nan"), 1.0], dtype=np.float32))[1] is False
    with pytest.raises(ValidationError):
        _format_pgvector_literal([float("nan"), 1.0])

    # Config storage_dir explicit None overrides env; "none" string disables disk storage
    monkeypatch.setenv("DOC_INTEL_STORAGE_DIR", str(tmp_path / "env_uploads"))
    cfg_override = DocIntelligenceConfig.from_env(storage_dir=None)
    assert cfg_override.storage_dir is None
    monkeypatch.setenv("DOC_INTEL_STORAGE_DIR", "none")
    cfg_none = DocIntelligenceConfig.from_env()
    assert cfg_none.storage_dir is None
    monkeypatch.delenv("DOC_INTEL_STORAGE_DIR", raising=False)

    # Provider defaults, embedding provider guard, and model prefix inference
    assert DEFAULT_LLM_MODELS["anthropic"] == "claude-sonnet-4-20250514"
    reg = ProviderRegistry()
    reg.register("openai", OpenAIProvider(client=FakeAsyncOpenAI()))
    with pytest.raises(ValidationError):
        reg.resolve_embedding(provider="anthropic")
    assert infer_provider_from_model("o3-mini") == "openai"
    assert infer_provider_from_model("my-o3-custom") is None
    assert infer_provider_from_model("models/text-embedding-004") == "gemini"
    await reg.close()

    # 2. Gemini schema normalization strips $defs/$ref/anyOf/additionalProperties
    gemini_payloads = []

    def _gem_handler(req: httpx.Request) -> httpx.Response:
        gemini_payloads.append(_json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": '{"name": "ok"}'}]},
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    gem_http = httpx.AsyncClient(transport=httpx.MockTransport(_gem_handler))
    gem = GeminiProvider(api_key="gk", http_client=gem_http)
    await gem.chat_complete(
        model="gemini-3.5-flash-lite",
        messages=[{"role": "user", "content": "Extract"}],
        json_mode=True,
        response_schema={
            "$defs": {"Tag": {"type": "object", "properties": {"id": {"type": "string"}}}},
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "name": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "tag": {"$ref": "#/$defs/Tag"},
            },
        },
    )
    sent_schema = gemini_payloads[0]["generationConfig"]["responseSchema"]
    schema_txt = _json.dumps(sent_schema)
    assert "$defs" not in schema_txt and "$ref" not in schema_txt
    assert "anyOf" not in schema_txt and "additionalProperties" not in schema_txt
    assert sent_schema["properties"]["name"] == {"type": "string", "nullable": True}
    await gem.close()

    # Anthropic coalesces consecutive user turns & raises ProviderError on SSE error event
    ant_payloads = []

    def _ant_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/v1/messages"):
            body = _json.loads(req.content.decode("utf-8"))
            ant_payloads.append(body)
            if body.get("stream"):
                sse = (
                    'event: error\n'
                    'data: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}\n\n'
                ).encode("utf-8")
                return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
            return httpx.Response(
                200,
                json={"content": [{"type": "text", "text": "Merged ok"}], "usage": {"input_tokens": 5, "output_tokens": 2}},
            )
        return httpx.Response(404)

    ant = AnthropicProvider(
        api_key="ak",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_ant_handler)),
        max_retries=1,
    )
    reply, _ = await ant.chat_complete(
        model="claude-sonnet-4-20250514",
        messages=[
            {"role": "user", "content": "First question"},
            {"role": "user", "content": "Second question"},
        ],
    )
    assert reply == "Merged ok"
    assert len(ant_payloads[0]["messages"]) == 1
    assert ant_payloads[0]["messages"][0]["role"] == "user"
    with pytest.raises(ProviderError):
        async for _ in ant.chat_stream(
            model="claude-sonnet-4-20250514",
            messages=[{"role": "user", "content": "Hi"}],
        ):
            pass
    await ant.close()

    oai_injected = OpenAIProvider(client=FakeAsyncOpenAI())
    await oai_injected.close()
    assert oai_injected._client is not None
    oai_owned = OpenAIProvider(api_key="test-key")
    _ = oai_owned._get_client()
    assert oai_owned._client is not None
    await oai_owned.close()
    assert oai_owned._client is None

    # 3. Hybrid min_score gating, history=0, agentic stream, and tool-strip synthesis
    stripped = _strip_tool_messages_for_synthesis(
        [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "t1"}]},
            {"role": "tool", "name": "search_kb", "content": "snippet"},
        ]
    )
    assert all(m["role"] != "tool" and "tool_calls" not in m for m in stripped)

    class _AgentToolFakeOpenAI(FakeAsyncOpenAI):
        def __init__(self) -> None:
            super().__init__()
            self.seen_messages = []
            base_create = self.chat.completions.create

            class _Chat:
                async def create(_, **kwargs):
                    self.seen_messages.append(kwargs.get("messages", []))
                    return await base_create(**kwargs)

            self.chat = SimpleNamespace(completions=_Chat())

    fake_oai = _AgentToolFakeOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'rag_hardening.db'}",
        storage_dir=None,
        openai_api_key="ok",
        conversation_history_limit=0,
    )
    async with AsyncDocIntelligence(cfg, openai_client=fake_oai) as sdk:
        kb = await sdk.create_knowledge_base("Hybrid KB")
        await sdk.upload_text(kb.id, "the alpha system handles invoices", title="a.txt")
        hits = await sdk.search(
            kb.id,
            "the zzzzz_nonexistent_token",
            search_mode="hybrid",
            min_score=0.95,
        )
        assert hits.results == []

        c1 = await sdk.chat(kb.id, "First turn", min_score=0.0)
        await sdk.chat(
            kb.id,
            "Second turn",
            conversation_id=c1.conversation_id,
            min_score=0.0,
        )
        last_sent = fake_oai.seen_messages[-1]
        assert not any("First turn" in str(m.get("content", "")) for m in last_sent)

        # Agentic stream executes cleanly when deferred into execute_prepared_stream
        stream_text = []
        async for chunk in sdk.chat_stream(
            kb.id, "Summarize invoices", agentic=True, min_score=0.0
        ):
            if chunk.delta:
                stream_text.append(chunk.delta)
        assert "Mocked " in "".join(stream_text)

    # 4. FastAPI unicode X-API-Key -> 401, CORS mixed '*' -> allow_credentials=False, PATCH clear, /chat forwarding, CLI guard
    monkeypatch.setenv("DOC_INTEL_CORS_ORIGINS", "http://a.test, *")
    origins, allow_creds = _cors_settings()
    assert origins == ["*"] and allow_creds is False
    monkeypatch.delenv("DOC_INTEL_CORS_ORIGINS", raising=False)

    monkeypatch.setenv("DOC_INTEL_API_KEY", "ascii-secret")
    with pytest.raises(Exception) as exc_info:
        await verify_api_key(x_api_key="clé-secrète", authorization=None)
    assert getattr(exc_info.value, "status_code", None) == 401
    monkeypatch.delenv("DOC_INTEL_API_KEY", raising=False)

    api_cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'api_patch.db'}",
        storage_dir=None,
        openai_api_key="ok",
    )
    api_sdk = AsyncDocIntelligence(api_cfg, openai_client=FakeAsyncOpenAI())
    await api_sdk.initialize()
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    app.dependency_overrides[get_doc_intelligence] = lambda: api_sdk
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as http:
            kb_r = await http.post("/api/v1/knowledge-bases", json={"name": "API KB"})
            kb_id = kb_r.json()["id"]
            ag_r = await http.post(
                "/api/v1/agents",
                json={
                    "name": "Clearable Agent",
                    "system_prompt": "Help users.",
                    "description": "Initial description",
                    "llm_model": "gpt-4o-mini",
                    "knowledge_base_ids": [kb_id],
                },
            )
            ag_id = ag_r.json()["id"]

            patch_r = await http.patch(
                f"/api/v1/agents/{ag_id}",
                json={"description": None, "llm_model": None},
            )
            assert patch_r.status_code == 200
            patched = patch_r.json()
            assert patched["description"] is None
            assert patched["llm_model"] is None
            assert patched["name"] == "Clearable Agent"

            chat_r = await http.post(
                "/api/v1/chat",
                json={
                    "agent_id": ag_id,
                    "messages": [{"role": "user", "content": "Hello agent"}],
                    "search_mode": "hybrid",
                    "agentic": True,
                },
            )
            assert chat_r.status_code == 200
    finally:
        await api_sdk.close()

    # CLI subcommand flag --db-url after subcommand + missing ingest file does not create orphan KB
    cli_db = tmp_path / "cli_missing.db"
    pkg_logger = logging.getLogger("doc_intelligence")
    prev_handlers = list(pkg_logger.handlers)
    prev_level = pkg_logger.level
    prev_propagate = pkg_logger.propagate
    try:
        rc = cli_main(
            [
                "ingest",
                "Ghost KB",
                str(tmp_path / "does_not_exist.txt"),
                "--db-url",
                f"sqlite+aiosqlite:///{cli_db}",
            ]
        )
        assert rc == 1
        _ = capsys.readouterr()
    finally:
        pkg_logger.handlers[:] = prev_handlers
        pkg_logger.setLevel(prev_level)
        pkg_logger.propagate = prev_propagate

    async with AsyncDocIntelligence(
        DocIntelligenceConfig(
            database_url=f"sqlite+aiosqlite:///{cli_db}",
            storage_dir=None,
            openai_api_key="ok",
        ),
        openai_client=FakeAsyncOpenAI(),
    ) as check_sdk:
        assert await check_sdk.get_knowledge_base_by_name("Ghost KB") is None






