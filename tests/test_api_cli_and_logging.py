"""FastAPI integration, authentication, CLI, and logging tests."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import get_doc_intelligence
from app.api.routes import router
from app.main import app as main_app
from doc_intelligence import (
    AsyncDocIntelligence,
    DocIntelligenceConfig,
    configure_logging,
    get_logger,
    redact_database_url,
)
from doc_intelligence.cli import main as cli_main
from tests.fakes import FakeAsyncOpenAI, build_fake_gemini_http_client


@pytest.mark.asyncio
async def test_fastapi_multi_kb_upload_search_and_chat(api_client):
    http, _, _ = api_client

    kb_resp = await http.post(
        "/api/v1/knowledge-bases",
        json={"name": "Support Docs", "description": "Support playbook"},
    )
    assert kb_resp.status_code == 201
    kb_id = kb_resp.json()["id"]

    list_kb_resp = await http.get("/api/v1/knowledge-bases")
    assert list_kb_resp.status_code == 200
    assert list_kb_resp.json()["total"] == 1

    upload_resp = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files=[
            (
                "files",
                ("billing.md", b"Billing invoices are issued monthly.", "text/markdown"),
            ),
            (
                "files",
                ("sla.txt", b"Enterprise SLA guarantees 99.9 percent uptime.", "text/plain"),
            ),
        ],
        data={"metadata": json.dumps({"env": "prod"})},
    )
    assert upload_resp.status_code == 201
    upload_json = upload_resp.json()
    assert upload_json["uploaded"] == 2
    doc_ids = [d["id"] for d in upload_json["documents"]]

    search_resp = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/search",
        json={"query": "Enterprise SLA uptime", "limit": 5, "min_score": 0.0},
    )
    assert search_resp.status_code == 200
    assert search_resp.json()["total_found"] >= 1

    chat_resp = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/chat",
        json={"messages": [{"role": "user", "content": "What is our SLA uptime?"}]},
    )
    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()
    assert chat_data["knowledge_base_id"] == kb_id
    assert len(chat_data["sources"]) >= 1

    convs_resp = await http.get(f"/api/v1/knowledge-bases/{kb_id}/conversations")
    assert convs_resp.status_code == 200
    assert convs_resp.json()["total"] == 1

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

    del_doc = await http.delete(
        f"/api/v1/knowledge-bases/{kb_id}/documents/{doc_ids[0]}"
    )
    assert del_doc.status_code == 200
    docs_after = await http.get(f"/api/v1/knowledge-bases/{kb_id}/documents")
    assert docs_after.json()["total"] == 1


@pytest.mark.asyncio
async def test_fastapi_app_health_patch_async_upload_and_delete(
    api_client, tmp_path: Path
):
    http, _, _ = api_client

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

    patch_resp = await http.patch(
        f"/api/v1/knowledge-bases/{kb_id}",
        json={"description": "Updated engineering wiki", "system_prompt": "Be concise."},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["description"] == "Updated engineering wiki"

    up_resp = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents?async_process=true",
        files=[
            ("files", ("runbook.md", b"Restart workers safely via CLI.", "text/markdown"))
        ],
    )
    assert up_resp.status_code == 201
    doc_id = up_resp.json()["documents"][0]["id"]

    doc_detail = await http.get(f"/api/v1/documents/{doc_id}")
    assert doc_detail.status_code == 200
    assert doc_detail.json()["status"] == "ready"
    assert doc_detail.json()["chunk_count"] >= 1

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


@pytest.mark.asyncio
async def test_fastapi_agent_endpoints_and_kb_agent_chat(api_client):
    http, _, fake_openai = api_client

    kb_resp = await http.post(
        "/api/v1/knowledge-bases",
        json={"name": "API Docs", "description": "REST guides"},
    )
    assert kb_resp.status_code == 201
    kb_id = kb_resp.json()["id"]

    kb_other = await http.post("/api/v1/knowledge-bases", json={"name": "Other KB"})
    other_kb_id = kb_other.json()["id"]

    await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files=[
            (
                "files",
                (
                    "auth.md",
                    b"Use Bearer API keys in Authorization header.",
                    "text/markdown",
                ),
            )
        ],
    )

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

    list_ag = await http.get(f"/api/v1/agents?knowledge_base_id={kb_id}")
    assert list_ag.status_code == 200
    assert list_ag.json()["total"] == 1

    get_ag = await http.get(f"/api/v1/agents/{agent_id}")
    assert get_ag.status_code == 200

    ag_chat = await http.post(
        f"/api/v1/agents/{agent_id}/chat",
        json={"messages": [{"role": "user", "content": "How do I authenticate?"}]},
    )
    assert ag_chat.status_code == 200
    assert ag_chat.json()["agent_id"] == agent_id
    assert ag_chat.json()["knowledge_base_id"] == kb_id
    assert fake_openai.chat.completions.calls[-1]["temperature"] == 0.1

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

    bad_scope = await http.post(
        f"/api/v1/agents/{agent_id}/chat",
        json={
            "knowledge_base_id": other_kb_id,
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert bad_scope.status_code == 400

    put_kb = await http.put(
        f"/api/v1/agents/{agent_id}/knowledge-bases/{other_kb_id}"
    )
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


@pytest.mark.asyncio
async def test_fastapi_multi_provider_routes(tmp_path: Path):
    gemini_calls = []
    gemini_http = build_fake_gemini_http_client(gemini_calls)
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


@pytest.mark.asyncio
async def test_fastapi_lifecycle_extract_summarize_and_cli(tmp_path: Path, capsys):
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
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content='{"summary": "API summary.", "document_type": "runbook", "language": "en", "key_topics": ["ops"]}'
                                    )
                                )
                            ],
                            usage=SimpleNamespace(
                                prompt_tokens=5, completion_tokens=3, total_tokens=8
                            ),
                        )
                    if "Extract JSON matching" in last or "Target JSON Schema" in last:
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content='{"service": "payments", "uptime": "99.9%"}'
                                    )
                                )
                            ],
                            usage=SimpleNamespace(
                                prompt_tokens=5, completion_tokens=3, total_tokens=8
                            ),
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
                files=[
                    (
                        "files",
                        (
                            "sla.md",
                            b"Payments service guarantees 99.9% uptime. " * 6,
                            "text/markdown",
                        ),
                    )
                ],
            )
            doc_id = up_resp.json()["documents"][0]["id"]

            sum_resp = await http.post(
                f"/api/v1/knowledge-bases/{kb_id}/documents/{doc_id}/summarize"
            )
            assert sum_resp.status_code == 200
            assert sum_resp.json()["document_type"] == "runbook"

            ext_resp = await http.post(
                "/api/v1/documents/extract",
                json={
                    "document_id": doc_id,
                    "json_schema": {
                        "type": "object",
                        "properties": {
                            "service": {"type": "string"},
                            "uptime": {"type": "string"},
                        },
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

            list_page = await http.get(
                f"/api/v1/knowledge-bases/{kb_id}/documents?limit=1&offset=0&status=ready"
            )
            assert list_page.status_code == 200
            assert list_page.json()["total"] == 1
    finally:
        await doc_intel.close()

    pkg_logger = logging.getLogger("doc_intelligence")
    prev_level = pkg_logger.level
    prev_propagate = pkg_logger.propagate
    prev_handlers = list(pkg_logger.handlers)
    try:
        rc = cli_main(
            [
                "--db-url",
                f"sqlite+aiosqlite:///{tmp_path / 'cli.db'}",
                "migrate-vectors",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert '"converted": 0' in out
    finally:
        pkg_logger.handlers[:] = prev_handlers
        pkg_logger.setLevel(prev_level)
        pkg_logger.propagate = prev_propagate


def test_logging_configuration_and_redaction(monkeypatch):
    pkg_logger = logging.getLogger("doc_intelligence")
    assert any(isinstance(h, logging.NullHandler) for h in pkg_logger.handlers)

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
        await client.upload_text(
            kb.id, "Telemetry docs explain SLA targets.", title="telemetry.txt"
        )
        await client.chat(kb.id, "What do telemetry docs explain?", min_score=0.0)
        await client.close()

    assert any(r.name.startswith("doc_intelligence") for r in caplog.records)
    full_log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert secret_key not in full_log_text
    assert "Logged KB" in full_log_text


@pytest.mark.asyncio
async def test_fastapi_retry_document_and_bulk_retry_failed(api_client):
    http, doc_intel, _ = api_client

    kb_resp = await http.post("/api/v1/knowledge-bases", json={"name": "Retry KB"})
    assert kb_resp.status_code == 201
    kb_id = kb_resp.json()["id"]

    # Upload one valid doc
    ok_up = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files=[("files", ("good.txt", b"Valid indexed document content.", "text/plain"))],
    )
    assert ok_up.status_code == 201
    good_doc_id = ok_up.json()["documents"][0]["id"]

    # Retrying an already-ready doc returns 400
    bad_retry = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents/{good_doc_id}/retry"
    )
    assert bad_retry.status_code == 400

    # Retrying a missing doc returns 404
    missing_retry = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents/nonexistent-id/retry"
    )
    assert missing_retry.status_code == 404

    # Upload two empty HTML files that fail extraction
    f1 = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files=[("files", ("empty1.html", b"<html><script>1</script></html>", "text/html"))],
    )
    assert f1.status_code == 400
    f2 = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files=[("files", ("empty2.html", b"<html><script>2</script></html>", "text/html"))],
    )
    assert f2.status_code == 400

    failed_docs = await doc_intel.list_documents(kb_id, status="failed")
    assert len(failed_docs) == 2
    by_name = {d.filename: d for d in failed_docs}

    # Fix empty1.html on disk and retry it individually via REST API
    Path(by_name["empty1.html"].file_path).write_text(
        "<html><p>Recovered single document</p></html>", encoding="utf-8"
    )
    single_retry = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents/{by_name['empty1.html'].id}/retry",
        params={"ocr_strategy": "auto", "vision_extraction": "false"},
    )
    assert single_retry.status_code == 200
    assert single_retry.json()["status"] == "ready"

    # Upload another failing doc, fix one, leave the other broken -> bulk retry recovers 1
    f3 = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        files=[("files", ("empty3.html", b"<html><script>3</script></html>", "text/html"))],
    )
    assert f3.status_code == 400
    failed_after = await doc_intel.list_documents(kb_id, status="failed")
    assert len(failed_after) == 2
    target_fix = next(d for d in failed_after if d.filename == "empty2.html")
    Path(target_fix.file_path).write_text(
        "<html><p>Recovered via bulk retry</p></html>", encoding="utf-8"
    )

    bulk_retry = await http.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents/retry-failed",
        params={"ocr_strategy": "auto"},
    )
    assert bulk_retry.status_code == 200
    bulk_json = bulk_retry.json()
    assert bulk_json["total"] == 1
    assert bulk_json["documents"][0]["id"] == target_fix.id
    assert bulk_json["documents"][0]["status"] == "ready"
    assert len(await doc_intel.list_documents(kb_id, status="failed")) == 1
