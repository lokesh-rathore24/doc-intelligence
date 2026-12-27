"""Unit and AppTest UI tests for the Document Intelligence Streamlit Studio."""

from __future__ import annotations

from pathlib import Path

import pytest
import requests

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from tests.fakes import (  # noqa: E402
    _FakeBackend,
    _FakeResponse,
    _install_backend,
)
from ui.api import check_health, stream_chat_events  # noqa: E402
from ui.embedded import (  # noqa: E402
    should_auto_start_embedded_api,
    sync_secrets_to_env,
)
from ui.styles import (  # noqa: E402
    escape_html,
    format_bytes,
    parse_json_object,
    score_variant,
    status_variant,
)

STREAMLIT_APP_PATH = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_ui_style_and_json_helpers() -> None:
    assert format_bytes(None) == "—"
    assert format_bytes(512) == "512 B"
    assert format_bytes(1536) == "1.5 KB"
    assert score_variant(0.85) == "emerald"
    assert score_variant(0.50) == "indigo"
    assert score_variant(0.20) == "amber"
    assert status_variant("ready") == "emerald"
    assert status_variant("processing") == "amber"
    assert status_variant("failed") == "red"
    assert escape_html("<script>x</script>") == "&lt;script&gt;x&lt;/script&gt;"

    parsed, err = parse_json_object('{"team": "platform"}')
    assert err is None and parsed == {"team": "platform"}

    parsed, err = parse_json_object("[1, 2]")
    assert parsed is None and "JSON object" in (err or "")

    parsed, err = parse_json_object("{bad")
    assert parsed is None and "Invalid JSON" in (err or "")


def test_check_health_and_sse_stream_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _FakeBackend(online=False)
    _install_backend(monkeypatch, backend)
    ok, data, err = check_health("http://localhost:8000")
    assert not ok
    assert data == {}
    assert "Connection refused" in (err or "")

    backend.online = True
    backend.seed_kb()
    ok, data, err = check_health("http://localhost:8000")
    assert ok and data["version"] == "0.2.0" and err is None

    # Test SSE streaming helper including error event handling
    at = AppTest.from_string("import streamlit as st\nst.write('ok')")
    at.run()

    def _error_post(url: str, **kwargs: Any) -> _FakeResponse:
        return _FakeResponse(
            lines=[
                "event: error",
                'data: {"error": "Missing OPENAI_API_KEY"}',
            ]
        )

    monkeypatch.setattr(requests, "post", _error_post)
    with pytest.raises(RuntimeError, match="Missing OPENAI_API_KEY"):
        list(
            stream_chat_events(
                "http://localhost:8000",
                "/api/v1/knowledge-bases/kb-1/chat",
                {"messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
        )


def test_streamlit_offline_onboarding(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _FakeBackend(online=False)
    _install_backend(monkeypatch, backend)

    at = AppTest.from_file(STREAMLIT_APP_PATH)
    at.run(timeout=15)
    assert not at.exception
    assert any("Cannot connect to Document Intelligence API" in m.value for m in at.markdown)


def test_streamlit_full_workspace_flows(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _FakeBackend(online=True)
    backend.seed_kb("kb-1", "Platform Docs")
    backend.seed_doc("kb-1", "doc-1", "01_platform_overview.md")
    backend.seed_agent("agent-1", "SLA Specialist", ["kb-1"])
    _install_backend(monkeypatch, backend)

    at = AppTest.from_file(STREAMLIT_APP_PATH)
    at.run(timeout=15)
    assert not at.exception

    # Chat workspace loads cleanly with banner and suggested prompts
    assert any("Platform Docs" in m.value for m in at.markdown)

    # Submit a chat message via chat_input (streaming)
    at.chat_input[0].set_value("What uptime is guaranteed?").run(timeout=15)
    assert not at.exception
    assert len(at.session_state["messages"]) == 2
    assert "Grounded answer for: What uptime is guaranteed?" in at.session_state["messages"][1]["content"]
    assert at.session_state["conversation_id"] == "conv-1"

    # Switch to Agent mode in Chat
    at.sidebar.radio[0].set_value("Agent").run(timeout=15)
    assert not at.exception
    assert any("SLA Specialist" in m.value for m in at.markdown)

    # Navigate to Documents workspace & paste a text note
    doc_nav = [b for b in at.sidebar.button if b.label == "Documents"][0]
    doc_nav.click().run(timeout=15)
    assert not at.exception
    assert any("Document Library" in s.value for s in at.subheader)
    paste_title = [t for t in at.main.text_input if "Document Filename" in t.label][0]
    paste_body = [t for t in at.main.text_area if "Document Content" in t.label][0]
    paste_title.set_value("ops-notes.md")
    paste_body.set_value("Runbook notes for failover.")
    paste_submit = [b for b in at.main.button if b.label == "Save & Index Note"][0]
    paste_submit.click().run(timeout=15)
    assert not at.exception
    assert any(d["filename"] == "ops-notes.md" for d in backend.docs["kb-1"])

    # Navigate to Semantic Search workspace & run a search
    search_nav = [b for b in at.sidebar.button if b.label == "Search"][0]
    search_nav.click().run(timeout=15)
    assert not at.exception
    query_input = [t for t in at.main.text_input if t.label == "Search Query"][0]
    query_input.set_value("Enterprise SLA uptime")
    search_btn = [b for b in at.main.button if b.label == "Search"][0]
    search_btn.click().run(timeout=15)
    assert not at.exception
    assert at.session_state["search_results"]["total_found"] == 1

    # Navigate to Knowledge Bases Studio, create a KB, then open edit mode
    kb_nav = [b for b in at.sidebar.button if b.label == "Knowledge Bases"][0]
    kb_nav.click().run(timeout=15)
    assert not at.exception
    kb_name_input = [t for t in at.main.text_input if t.label == "Name *"][0]
    kb_name_input.set_value("Security Policies")
    create_kb_btn = [b for b in at.main.button if b.label == "Create Knowledge Base"][0]
    create_kb_btn.click().run(timeout=15)
    assert not at.exception
    assert any(kb["name"] == "Security Policies" for kb in backend.kbs.values())

    edit_kb_btn = [b for b in at.main.button if b.label == "Edit"][0]
    edit_kb_btn.click().run(timeout=15)
    assert not at.exception
    assert at.session_state["editing_kb_id"] is not None

    # Navigate to Agents Studio, create an Agent, then open edit mode
    ag_nav = [b for b in at.sidebar.button if b.label == "Agents"][0]
    ag_nav.click().run(timeout=15)
    assert not at.exception
    ag_name_input = [t for t in at.main.text_input if t.label == "Agent Name *"][0]
    ag_prompt_input = [t for t in at.main.text_area if t.label == "System Prompt *"][0]
    ag_name_input.set_value("Compliance Auditor")
    ag_prompt_input.set_value("Review security documents strictly.")
    create_ag_btn = [b for b in at.main.button if b.label == "Create Agent"][0]
    create_ag_btn.click().run(timeout=15)
    assert not at.exception
    assert any(a["name"] == "Compliance Auditor" for a in backend.agents.values())

    edit_ag_btn = [b for b in at.main.button if b.label == "Edit"][0]
    edit_ag_btn.click().run(timeout=15)
    assert not at.exception
    assert at.session_state["editing_agent_id"] is not None


def test_embedded_secrets_sync_and_auto_start_logic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import ui.embedded as emb

    monkeypatch.delenv("DOC_INTEL_EMBEDDED_API", raising=False)
    monkeypatch.delenv("DOC_INTEL_API_URL", raising=False)
    monkeypatch.setattr(emb, "is_streamlit_cloud", lambda: False)
    assert should_auto_start_embedded_api() is False

    monkeypatch.setenv("DOC_INTEL_EMBEDDED_API", "true")
    assert should_auto_start_embedded_api() is True

    monkeypatch.setenv("DOC_INTEL_EMBEDDED_API", "auto")
    monkeypatch.setattr(emb, "is_streamlit_cloud", lambda: True)
    assert should_auto_start_embedded_api() is True

    monkeypatch.setenv("DOC_INTEL_API_URL", "https://api.example.com")
    assert should_auto_start_embedded_api() is False

    # Test secrets -> os.environ syncing without overriding existing env vars
    monkeypatch.delenv("FAKE_SECRET_KEY", raising=False)
    monkeypatch.setenv("EXISTING_ENV_KEY", "from-env")
    monkeypatch.setattr(
        st,
        "secrets",
        {
            "FAKE_SECRET_KEY": "from-secret",
            "EXISTING_ENV_KEY": "should-not-override",
            "LOAD_SAMPLE_DATA": True,
            "env": {"NESTED_FLAG": 42},
        },
        raising=False,
    )
    sync_secrets_to_env()
    assert os.environ["FAKE_SECRET_KEY"] == "from-secret"
    assert os.environ["EXISTING_ENV_KEY"] == "from-env"
    assert os.environ["LOAD_SAMPLE_DATA"] == "true"
    assert os.environ["NESTED_FLAG"] == "42"


def test_streamlit_start_builtin_api_button(monkeypatch: pytest.MonkeyPatch) -> None:
    import ui.embedded as emb

    backend = _FakeBackend(online=False)
    _install_backend(monkeypatch, backend)
    monkeypatch.delenv("DOC_INTEL_EMBEDDED_API", raising=False)

    def _fake_ensure_embedded():
        backend.online = True
        backend.seed_kb("kb-emb", "Embedded KB")
        return "http://127.0.0.1:18088", None

    monkeypatch.setattr(emb, "ensure_embedded_api", _fake_ensure_embedded)

    at = AppTest.from_file(STREAMLIT_APP_PATH)
    at.run(timeout=15)
    assert not at.exception
    assert any("Cannot connect to Document Intelligence API" in m.value for m in at.markdown)

    start_btn = [b for b in at.main.button if b.label == "Start Built-in API Server"][0]
    start_btn.click().run(timeout=15)
    assert not at.exception
    assert at.session_state["api_base_url"] == "http://127.0.0.1:18088"
    assert at.session_state["_embedded_api_active"] is True
    assert any("Embedded KB" in m.value for m in at.markdown)


def test_streamlit_open_landing_rag_controls_and_doc_ai_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _FakeBackend(online=True)
    _install_backend(monkeypatch, backend)

    # 1. Empty workspace shows Open Landing Hero & Quickstart button
    at = AppTest.from_file(STREAMLIT_APP_PATH)
    at.run(timeout=15)
    assert not at.exception
    assert any("Open Document Intelligence Studio" in m.value for m in at.markdown)

    demo_btn = [b for b in at.main.button if b.label == "Try Quickstart Demo KB"][0]
    demo_btn.click().run(timeout=15)
    assert not at.exception
    assert any(kb["name"] == "Quickstart Demo KB" for kb in backend.kbs.values())

    # 2. Advanced RAG controls in Chat are forwarded in /chat payload
    at.session_state["chat_search_mode"] = "vector"
    at.session_state["chat_rerank"] = True
    at.session_state["chat_expand_neighbors"] = 2
    at.session_state["chat_rewrite_query"] = True
    at.session_state["chat_agentic"] = True
    at.session_state["chat_max_agent_steps"] = 6
    at.chat_input[0].set_value("Explain hybrid search").run(timeout=15)
    assert not at.exception
    chat_payload = [
        p for m, u, p in backend.payloads_log if m == "POST" and u.endswith("/chat")
    ][-1]
    assert chat_payload["search_mode"] == "vector"
    assert chat_payload["rerank"] is True
    assert chat_payload["expand_neighbors"] == 2
    assert chat_payload["rewrite_query"] is True
    assert chat_payload["agentic"] is True
    assert chat_payload["max_agent_steps"] == 6

    # 3. Search view forwards rerank & expand_neighbors
    search_nav = [b for b in at.sidebar.button if b.label == "Search"][0]
    search_nav.click().run(timeout=15)
    assert not at.exception
    rerank_toggle = [t for t in at.main.toggle if t.label == "Rerank Results"][0]
    rerank_toggle.set_value(True)
    neighbors_slider = [
        s for s in at.main.slider if s.label == "Neighbor Context Window"
    ][0]
    neighbors_slider.set_value(1)
    query_input = [t for t in at.main.text_input if t.label == "Search Query"][0]
    query_input.set_value("Hybrid RAG")
    [b for b in at.main.button if b.label == "Search"][0].click().run(timeout=15)
    assert not at.exception
    search_payload = [
        p for m, u, p in backend.payloads_log if m == "POST" and u.endswith("/search")
    ][-1]
    assert search_payload["rerank"] is True
    assert search_payload["expand_neighbors"] == 1

    # 4. Documents view exposes valid OCR options, OCR Preview tab, and Reprocess OCR controls
    doc_nav = [b for b in at.sidebar.button if b.label == "Documents"][0]
    doc_nav.click().run(timeout=15)
    assert not at.exception
    ocr_box = [s for s in at.main.selectbox if "OCR Strategy" in s.label][0]
    assert ocr_box.options == ["auto", "always", "never"]
    preview_ocr_box = [s for s in at.main.selectbox if s.label == "Preview OCR Strategy"][0]
    assert preview_ocr_box.options == ["auto", "always", "never"]
    assert any(b.label == "Run OCR Preview" for b in at.main.button)
    reproc_ocr_box = [s for s in at.main.selectbox if s.label == "Reprocess OCR"][0]
    assert reproc_ocr_box.options == ["auto", "always", "never"]
    reproc_ocr_box.set_value("always")
    [t for t in at.main.toggle if t.label == "Vision fallback"][0].set_value(True)

    [b for b in at.main.button if b.label == "AI Summarize & Tag"][0].click().run(timeout=15)
    assert not at.exception
    assert any("Platform overview summary." in i.value for i in at.info)

    [b for b in at.main.button if b.label == "Run Structured Extraction"][0].click().run(timeout=15)
    assert not at.exception
    assert any(u.endswith("/api/v1/documents/extract") for _, u in backend.requests_log)

    [b for b in at.main.button if b.label == "Reindex KB"][0].click().run(timeout=15)
    assert not at.exception
    assert any(u.endswith("/reindex") for _, u in backend.requests_log)

    [b for b in at.main.button if b.label == "Reprocess Document"][0].click().run(timeout=15)
    assert not at.exception
    assert any(u.endswith("/reprocess") for _, u in backend.requests_log)

    # 5. Failed documents surface prominent Retry Indexing button and Retry Failed under failed filter
    kb_id = next(iter(backend.kbs.keys()))
    failed_doc = backend.seed_doc(kb_id, "doc-fail-1", "scan_broken.pdf", status="failed")
    failed_doc["error_message"] = "OCR timeout"
    at.run(timeout=15)
    assert not at.exception
    assert any(b.label == "Retry Indexing" for b in at.main.button)
    assert any(b.label == "Retry Failed" for b in at.main.button)
    [b for b in at.main.button if b.label == "Retry Indexing"][0].click().run(timeout=15)
    assert not at.exception
    assert any(u.endswith("/doc-fail-1/retry") for _, u in backend.requests_log)
    assert failed_doc["status"] == "ready"

    # Filtering by status="failed" keeps Retry Failed visible and executes bulk retry
    failed_doc2 = backend.seed_doc(kb_id, "doc-fail-2", "scan_broken_2.pdf", status="failed")
    failed_doc2["error_message"] = "Rate limit"
    at.session_state["doc_lib_status_filter"] = "failed"
    at.run(timeout=15)
    assert not at.exception
    [b for b in at.main.button if b.label == "Retry Failed"][0].click().run(timeout=15)
    assert not at.exception
    assert any(u.endswith("/documents/retry-failed") for _, u in backend.requests_log)
    assert failed_doc2["status"] == "ready"
