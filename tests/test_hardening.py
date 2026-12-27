"""Cross-cutting security, provider edge-case, RAG, API, and CLI hardening tests."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.dependencies import get_doc_intelligence, verify_api_key
from app.api.routes import router
from app.main import _cors_settings
from doc_intelligence import (
    DEFAULT_LLM_MODELS,
    AnthropicProvider,
    AsyncDocIntelligence,
    DocIntelligenceConfig,
    GeminiProvider,
    OpenAIProvider,
    ProviderError,
    ProviderRegistry,
    ValidationError,
)
from doc_intelligence.cli import main as cli_main
from doc_intelligence.db.backends import _format_pgvector_literal
from doc_intelligence.db.vector_store import _deserialize_vector, _normalize_vector
from doc_intelligence.providers import infer_provider_from_model
from doc_intelligence.rag.agent_runner import _strip_tool_messages_for_synthesis
from tests.fakes import FakeAsyncOpenAI


@pytest.mark.asyncio
async def test_review_hardening_security_providers_rag_and_api(
    tmp_path: Path, monkeypatch, capsys
):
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

    assert _normalize_vector(np.array([float("nan"), 1.0], dtype=np.float32))[1] is False
    with pytest.raises(ValidationError):
        _format_pgvector_literal([float("nan"), 1.0])

    monkeypatch.setenv("DOC_INTEL_STORAGE_DIR", str(tmp_path / "env_uploads"))
    cfg_override = DocIntelligenceConfig.from_env(storage_dir=None)
    assert cfg_override.storage_dir is None
    monkeypatch.setenv("DOC_INTEL_STORAGE_DIR", "none")
    cfg_none = DocIntelligenceConfig.from_env()
    assert cfg_none.storage_dir is None
    monkeypatch.delenv("DOC_INTEL_STORAGE_DIR", raising=False)

    assert DEFAULT_LLM_MODELS["anthropic"] == "claude-sonnet-4-20250514"
    reg = ProviderRegistry()
    reg.register("openai", OpenAIProvider(client=FakeAsyncOpenAI()))
    with pytest.raises(ValidationError):
        reg.resolve_embedding(provider="anthropic")
    assert infer_provider_from_model("o3-mini") == "openai"
    assert infer_provider_from_model("my-o3-custom") is None
    assert infer_provider_from_model("models/text-embedding-004") == "gemini"
    await reg.close()

    gemini_payloads = []

    def _gem_handler(req: httpx.Request) -> httpx.Response:
        gemini_payloads.append(json.loads(req.content.decode("utf-8")))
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
            "$defs": {
                "Tag": {"type": "object", "properties": {"id": {"type": "string"}}}
            },
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "name": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "tag": {"$ref": "#/$defs/Tag"},
            },
        },
    )
    sent_schema = gemini_payloads[0]["generationConfig"]["responseSchema"]
    schema_txt = json.dumps(sent_schema)
    assert "$defs" not in schema_txt and "$ref" not in schema_txt
    assert "anyOf" not in schema_txt and "additionalProperties" not in schema_txt
    assert sent_schema["properties"]["name"] == {"type": "string", "nullable": True}
    await gem.close()

    ant_payloads = []

    def _ant_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/v1/messages"):
            body = json.loads(req.content.decode("utf-8"))
            ant_payloads.append(body)
            if body.get("stream"):
                sse = (
                    "event: error\n"
                    'data: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}\n\n'
                ).encode("utf-8")
                return httpx.Response(
                    200, content=sse, headers={"content-type": "text/event-stream"}
                )
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "Merged ok"}],
                    "usage": {"input_tokens": 5, "output_tokens": 2},
                },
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

        stream_text = []
        async for chunk in sdk.chat_stream(
            kb.id, "Summarize invoices", agentic=True, min_score=0.0
        ):
            if chunk.delta:
                stream_text.append(chunk.delta)
        assert "Mocked " in "".join(stream_text)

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
