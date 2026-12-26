"""Unit and AppTest UI tests for the Document Intelligence Streamlit Studio."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import requests

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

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


class _FakeResponse:
    """Lightweight requests.Response stand-in for offline AppTest verification."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        json_data: Any = None,
        lines: Optional[List[str]] = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self._lines = lines or []
        self.text = text or (json.dumps(json_data) if json_data is not None else "")
        self.content = self.text.encode("utf-8") if self.text else b""

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            exc = requests.exceptions.HTTPError(
                f"{self.status_code} Error", response=self
            )
            raise exc

    def json(self) -> Any:
        return self._json_data

    def iter_lines(self, decode_unicode: bool = True):
        for line in self._lines:
            yield line if decode_unicode else line.encode("utf-8")

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class _FakeBackend:
    """Stateful mock of the FastAPI /api/v1 endpoints."""

    def __init__(self, *, online: bool = True) -> None:
        self.online = online
        self.kbs: Dict[str, Dict[str, Any]] = {}
        self.docs: Dict[str, List[Dict[str, Any]]] = {}
        self.agents: Dict[str, Dict[str, Any]] = {}
        self.conversations: Dict[str, Dict[str, Any]] = {}
        self.requests_log: List[tuple] = []
        self.payloads_log: List[tuple] = []

    def seed_kb(self, kb_id: str = "kb-1", name: str = "Platform Docs") -> Dict[str, Any]:
        kb = {
            "id": kb_id,
            "name": name,
            "description": "Core technical documentation",
            "system_prompt": None,
            "embedding_provider": "openai",
            "embedding_model": "text-embedding-3-small",
            "llm_provider": "openai",
            "llm_model": "gpt-3.5-turbo",
            "chunk_size": 2000,
            "chunk_overlap": 200,
            "min_chunk_size": 200,
            "chunking_strategy": "recursive",
            "metadata": {},
            "document_count": len(self.docs.get(kb_id, [])),
            "created_at": "2026-12-24T10:00:00",
            "updated_at": "2026-12-24T10:00:00",
        }
        self.kbs[kb_id] = kb
        self.docs.setdefault(kb_id, [])
        return kb

    def seed_doc(
        self,
        kb_id: str = "kb-1",
        doc_id: str = "doc-1",
        filename: str = "01_platform_overview.md",
        status: str = "ready",
    ) -> Dict[str, Any]:
        doc = {
            "id": doc_id,
            "knowledge_base_id": kb_id,
            "filename": filename,
            "file_path": f"./data/uploads/{kb_id}/{filename}",
            "content_type": "text/markdown",
            "file_size": 2048,
            "content_hash": "abc123def456",
            "status": status,
            "error_message": None,
            "uploaded_at": "2026-12-24T10:05:00",
            "chunk_count": 4,
            "metadata": {"team": "platform"},
            "deduplicated": False,
        }
        self.docs.setdefault(kb_id, []).append(doc)
        if kb_id in self.kbs:
            self.kbs[kb_id]["document_count"] = len(self.docs[kb_id])
        return doc

    def seed_agent(
        self,
        agent_id: str = "agent-1",
        name: str = "SLA Specialist",
        kb_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        agent = {
            "id": agent_id,
            "name": name,
            "description": "Checks uptime SLAs and policies",
            "system_prompt": "You are a precise SLA specialist.",
            "knowledge_base_ids": kb_ids if kb_ids is not None else ["kb-1"],
            "llm_provider": "openai",
            "llm_model": "gpt-3.5-turbo",
            "temperature": 0.2,
            "max_tokens": None,
            "use_knowledge_base": True,
            "retrieval_limit": 10,
            "min_similarity_score": 0.3,
            "max_per_document": 3,
            "default_filters": {},
            "metadata": {},
            "created_at": "2026-12-24T10:10:00",
            "updated_at": "2026-12-24T10:10:00",
        }
        self.agents[agent_id] = agent
        return agent

    def handle_get(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.requests_log.append(("GET", url))
        if not self.online:
            raise requests.exceptions.ConnectionError("Connection refused")
        if url.endswith("/health"):
            return _FakeResponse(json_data={"status": "ok", "version": "0.2.0"})
        return self.handle_request("GET", url, **kwargs)

    def handle_request(self, method: str, url: str, **kwargs: Any) -> _FakeResponse:
        self.requests_log.append((method, url))
        if "json" in kwargs and kwargs["json"] is not None:
            self.payloads_log.append((method, url, kwargs["json"]))
        if not self.online:
            raise requests.exceptions.ConnectionError("Connection refused")

        path = "/" + url.split("://", 1)[1].split("/", 1)[1]

        if method == "GET" and path == "/api/v1/knowledge-bases":
            for kid, kb in self.kbs.items():
                kb["document_count"] = len(self.docs.get(kid, []))
            return _FakeResponse(
                json_data={
                    "total": len(self.kbs),
                    "knowledge_bases": list(self.kbs.values()),
                }
            )

        if method == "POST" and path == "/api/v1/knowledge-bases":
            payload = kwargs.get("json") or {}
            kb_id = f"kb-{len(self.kbs) + 1}"
            kb = {
                "id": kb_id,
                "name": payload["name"],
                "description": payload.get("description"),
                "system_prompt": payload.get("system_prompt"),
                "embedding_provider": payload.get("embedding_provider") or "openai",
                "embedding_model": payload.get("embedding_model") or "text-embedding-3-small",
                "llm_provider": payload.get("llm_provider") or "openai",
                "llm_model": payload.get("llm_model") or "gpt-3.5-turbo",
                "chunk_size": payload.get("chunk_size") or 2000,
                "chunk_overlap": payload.get("chunk_overlap") or 200,
                "min_chunk_size": payload.get("min_chunk_size") or 200,
                "chunking_strategy": payload.get("chunking_strategy") or "recursive",
                "metadata": payload.get("metadata") or {},
                "document_count": 0,
                "created_at": "2026-12-24T10:00:00",
                "updated_at": "2026-12-24T10:00:00",
            }
            self.kbs[kb_id] = kb
            self.docs[kb_id] = []
            return _FakeResponse(status_code=201, json_data=kb)

        if method == "PATCH" and path.startswith("/api/v1/knowledge-bases/"):
            kb_id = path.split("/")[-1]
            kb = self.kbs[kb_id]
            payload = kwargs.get("json") or {}
            for key, val in payload.items():
                if val is not None:
                    kb[key] = val
            return _FakeResponse(json_data=kb)

        if method == "DELETE" and path.startswith("/api/v1/knowledge-bases/") and "/documents/" not in path:
            kb_id = path.split("/")[-1]
            self.kbs.pop(kb_id, None)
            self.docs.pop(kb_id, None)
            return _FakeResponse(json_data={"deleted": True, "id": kb_id, "resource": "knowledge_base"})

        if method == "GET" and path.endswith("/documents"):
            kb_id = path.split("/")[-2]
            docs = self.docs.get(kb_id, [])
            return _FakeResponse(
                json_data={"knowledge_base_id": kb_id, "total": len(docs), "documents": docs}
            )

        if method == "POST" and path.endswith("/documents"):
            kb_id = path.split("/")[-2]
            files = kwargs.get("files") or []
            created = []
            for _field, file_tuple in files:
                fname = file_tuple[0]
                doc = self.seed_doc(kb_id, f"doc-{len(self.docs.get(kb_id, [])) + 1}", fname)
                created.append(doc)
            return _FakeResponse(
                status_code=201,
                json_data={"knowledge_base_id": kb_id, "uploaded": len(created), "documents": created},
            )

        if method == "DELETE" and "/documents/" in path:
            parts = path.split("/")
            kb_id, doc_id = parts[-3], parts[-1]
            self.docs[kb_id] = [d for d in self.docs.get(kb_id, []) if d["id"] != doc_id]
            return _FakeResponse(json_data={"deleted": True, "id": doc_id, "resource": "document"})

        if method == "POST" and path.endswith("/reindex"):
            kb_id = path.split("/")[-2]
            docs = self.docs.get(kb_id, [])
            return _FakeResponse(
                json_data={"knowledge_base_id": kb_id, "total": len(docs), "documents": docs}
            )

        if method == "POST" and path.endswith("/reprocess"):
            parts = path.split("/")
            kb_id, doc_id = parts[-4], parts[-2]
            doc = next(d for d in self.docs[kb_id] if d["id"] == doc_id)
            return _FakeResponse(json_data=doc)

        if method == "POST" and path.endswith("/summarize"):
            parts = path.split("/")
            kb_id, doc_id = parts[-4], parts[-2]
            return _FakeResponse(
                json_data={
                    "document_id": doc_id,
                    "knowledge_base_id": kb_id,
                    "filename": "platform_overview.md",
                    "summary": "Platform overview summary.",
                    "document_type": "guide",
                    "language": "en",
                    "key_topics": ["rag", "search"],
                    "persisted": True,
                }
            )

        if method == "POST" and path == "/api/v1/documents/extract":
            return _FakeResponse(
                json_data={"data": {"title": "Platform Guide", "key_points": ["Hybrid RAG"]}}
            )

        if method == "POST" and path.endswith("/search"):
            kb_id = path.split("/")[-2]
            payload = kwargs.get("json") or {}
            chunk = {
                "chunk_id": "chunk-1",
                "text": "Enterprise SLA guarantees 99.9% monthly uptime.",
                "metadata": {
                    "document_id": "doc-1",
                    "document_filename": "01_platform_overview.md",
                    "knowledge_base_id": kb_id,
                    "chunk_index": 0,
                },
                "similarity_score": 0.91,
            }
            return _FakeResponse(
                json_data={
                    "knowledge_base_id": kb_id,
                    "query": payload.get("query", ""),
                    "results": [chunk],
                    "total_found": 1,
                }
            )

        if method == "GET" and path == "/api/v1/agents":
            return _FakeResponse(
                json_data={"total": len(self.agents), "agents": list(self.agents.values())}
            )

        if method == "POST" and path == "/api/v1/agents":
            payload = kwargs.get("json") or {}
            aid = f"agent-{len(self.agents) + 1}"
            agent = {
                "id": aid,
                "name": payload["name"],
                "description": payload.get("description"),
                "system_prompt": payload["system_prompt"],
                "knowledge_base_ids": payload.get("knowledge_base_ids") or [],
                "llm_provider": payload.get("llm_provider"),
                "llm_model": payload.get("llm_model"),
                "temperature": payload.get("temperature", 0.7),
                "max_tokens": payload.get("max_tokens"),
                "use_knowledge_base": payload.get("use_knowledge_base", True),
                "retrieval_limit": payload.get("retrieval_limit", 10),
                "min_similarity_score": payload.get("min_similarity_score", 0.3),
                "max_per_document": payload.get("max_per_document", 3),
                "default_filters": payload.get("default_filters") or {},
                "metadata": {},
                "created_at": "2026-12-24T10:10:00",
                "updated_at": "2026-12-24T10:10:00",
            }
            self.agents[aid] = agent
            return _FakeResponse(status_code=201, json_data=agent)

        if method == "PATCH" and path.startswith("/api/v1/agents/"):
            aid = path.split("/")[-1]
            agent = self.agents[aid]
            payload = kwargs.get("json") or {}
            for key, val in payload.items():
                if val is not None:
                    agent[key] = val
            return _FakeResponse(json_data=agent)

        if method == "GET" and path.endswith("/conversations"):
            convs = [
                {
                    "conversation_id": cid,
                    "knowledge_base_id": c.get("knowledge_base_id"),
                    "agent_id": c.get("agent_id"),
                    "title": c.get("title"),
                    "created_at": "2026-12-24T10:15:00",
                    "updated_at": "2026-12-24T10:15:00",
                    "message_count": len(c.get("messages", [])),
                    "preview": c.get("title") or "Chat",
                }
                for cid, c in self.conversations.items()
            ]
            return _FakeResponse(json_data={"total": len(convs), "conversations": convs})

        if method == "GET" and path.startswith("/api/v1/conversations/"):
            cid = path.split("/")[-1]
            return _FakeResponse(json_data=self.conversations[cid])

        if method == "POST" and path.endswith("/chat"):
            payload = kwargs.get("json") or {}
            cid = payload.get("conversation_id") or f"conv-{len(self.conversations) + 1}"
            user_text = payload["messages"][-1]["content"]
            answer = f"Grounded answer for: {user_text}"
            sources = [
                {
                    "knowledge_base_id": "kb-1",
                    "document_id": "doc-1",
                    "document_filename": "01_platform_overview.md",
                    "chunk_id": "chunk-1",
                    "chunk_index": 0,
                    "similarity_score": 0.88,
                    "text_preview": "Enterprise SLA guarantees 99.9% uptime.",
                }
            ]
            usage = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
            self.conversations[cid] = {
                "conversation_id": cid,
                "knowledge_base_id": "kb-1",
                "agent_id": None,
                "title": user_text[:60],
                "created_at": "2026-12-24T10:15:00",
                "updated_at": "2026-12-24T10:15:00",
                "messages": [
                    {"id": "m1", "role": "user", "content": user_text, "created_at": "2026-12-24T10:15:00", "metadata": {}},
                    {
                        "id": "m2",
                        "role": "assistant",
                        "content": answer,
                        "created_at": "2026-12-24T10:15:01",
                        "metadata": {"sources": sources, "usage": usage, "provider": "openai", "model": "gpt-3.5-turbo"},
                    },
                ],
            }
            return _FakeResponse(
                json_data={
                    "message": {"role": "assistant", "content": answer},
                    "conversation_id": cid,
                    "knowledge_base_id": "kb-1",
                    "sources": sources,
                    "usage": usage,
                }
            )

        return _FakeResponse(status_code=404, json_data={"detail": f"Unhandled {method} {path}"})

    def handle_post(self, url: str, **kwargs: Any) -> _FakeResponse:
        if kwargs.get("stream"):
            self.requests_log.append(("POST_STREAM", url))
            resp = self.handle_request("POST", url, **kwargs)
            data = resp.json()
            answer = data["message"]["content"]
            cid = data["conversation_id"]
            lines = [
                "data: " + json.dumps({"delta": answer[:12], "conversation_id": cid, "done": False}),
                "data: " + json.dumps({"delta": answer[12:], "conversation_id": cid, "done": False}),
                "data: "
                + json.dumps(
                    {
                        "delta": "",
                        "conversation_id": cid,
                        "done": True,
                        "sources": data["sources"],
                        "usage": data["usage"],
                    }
                ),
            ]
            return _FakeResponse(lines=lines)
        return self.handle_request("POST", url, **kwargs)


def _install_backend(monkeypatch: pytest.MonkeyPatch, backend: _FakeBackend) -> None:
    monkeypatch.setattr(requests, "get", backend.handle_get)
    monkeypatch.setattr(requests, "request", backend.handle_request)
    monkeypatch.setattr(requests, "post", backend.handle_post)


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

    # 4. Documents view exposes valid OCR options + Reindex, Summarize, Reprocess, Extract JSON
    doc_nav = [b for b in at.sidebar.button if b.label == "Documents"][0]
    doc_nav.click().run(timeout=15)
    assert not at.exception
    ocr_box = [s for s in at.main.selectbox if "OCR Strategy" in s.label][0]
    assert ocr_box.options == ["auto", "always", "never"]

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
