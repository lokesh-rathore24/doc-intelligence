"""Shared offline fake clients, transport mocks, and UI test backends."""

from __future__ import annotations

import hashlib
import json
import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
import pytest
import requests


def deterministic_embedding(text: str, dim: int = 32) -> List[float]:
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


_deterministic_embedding = deterministic_embedding


class _FakeEmbeddingsResource:
    async def create(self, *, model: str, input):
        texts = [input] if isinstance(input, str) else list(input)
        data = [
            SimpleNamespace(index=i, embedding=deterministic_embedding(t))
            for i, t in enumerate(texts)
        ]
        return SimpleNamespace(data=data)


class _FakeChatCompletionsResource:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        messages = kwargs.get("messages", [])
        last_user = messages[-1]["content"] if messages else ""

        if "Return ONLY valid raw JSON" in last_user:
            payload = json.dumps({"chunks": ["Chunk A content", "Chunk B content"]})
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
                usage=SimpleNamespace(
                    prompt_tokens=20, completion_tokens=10, total_tokens=30
                ),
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
            usage=SimpleNamespace(
                prompt_tokens=25, completion_tokens=12, total_tokens=37
            ),
        )


class FakeAsyncOpenAI:
    """Offline drop-in replacement for AsyncOpenAI."""

    def __init__(self) -> None:
        self.embeddings = _FakeEmbeddingsResource()
        self.chat = SimpleNamespace(completions=_FakeChatCompletionsResource())


def build_fake_gemini_http_client(recorded_requests: list) -> httpx.AsyncClient:
    """Create an httpx.AsyncClient backed by MockTransport simulating Gemini REST API."""

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content.decode("utf-8"))
                if request.content
                else {},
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
                embeddings.append({"values": deterministic_embedding(text)})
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
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"text": "stream reply."}],
                            }
                        }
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
                                            {
                                                "chunks": [
                                                    "Gemini chunk one",
                                                    "Gemini chunk two",
                                                ]
                                            }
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
                                    {
                                        "text": f"Gemini response for: {user_text[:100]}"
                                    }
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


_build_fake_gemini_http_client = build_fake_gemini_http_client


class FakeUIResponse:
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

    def __enter__(self) -> "FakeUIResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


_FakeResponse = FakeUIResponse


class FakeUIBackend:
    """Stateful mock of the FastAPI /api/v1 endpoints for Streamlit UI tests."""

    def __init__(self, *, online: bool = True) -> None:
        self.online = online
        self.kbs: Dict[str, Dict[str, Any]] = {}
        self.docs: Dict[str, List[Dict[str, Any]]] = {}
        self.agents: Dict[str, Dict[str, Any]] = {}
        self.conversations: Dict[str, Dict[str, Any]] = {}
        self.requests_log: List[tuple] = []
        self.payloads_log: List[tuple] = []

    def seed_kb(
        self, kb_id: str = "kb-1", name: str = "Platform Docs"
    ) -> Dict[str, Any]:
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

    def handle_get(self, url: str, **kwargs: Any) -> FakeUIResponse:
        self.requests_log.append(("GET", url))
        if not self.online:
            raise requests.exceptions.ConnectionError("Connection refused")
        if url.endswith("/health"):
            return FakeUIResponse(json_data={"status": "ok", "version": "0.2.0"})
        return self.handle_request("GET", url, **kwargs)

    def handle_request(
        self, method: str, url: str, **kwargs: Any
    ) -> FakeUIResponse:
        self.requests_log.append((method, url))
        if "json" in kwargs and kwargs["json"] is not None:
            self.payloads_log.append((method, url, kwargs["json"]))
        if not self.online:
            raise requests.exceptions.ConnectionError("Connection refused")

        path = "/" + url.split("://", 1)[1].split("/", 1)[1]

        if method == "GET" and path == "/api/v1/knowledge-bases":
            for kid, kb in self.kbs.items():
                kb["document_count"] = len(self.docs.get(kid, []))
            return FakeUIResponse(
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
                "embedding_model": payload.get("embedding_model")
                or "text-embedding-3-small",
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
            return FakeUIResponse(status_code=201, json_data=kb)

        if method == "PATCH" and path.startswith("/api/v1/knowledge-bases/"):
            kb_id = path.split("/")[-1]
            kb = self.kbs[kb_id]
            payload = kwargs.get("json") or {}
            for key, val in payload.items():
                if val is not None:
                    kb[key] = val
            return FakeUIResponse(json_data=kb)

        if (
            method == "DELETE"
            and path.startswith("/api/v1/knowledge-bases/")
            and "/documents/" not in path
        ):
            kb_id = path.split("/")[-1]
            self.kbs.pop(kb_id, None)
            self.docs.pop(kb_id, None)
            return FakeUIResponse(
                json_data={"deleted": True, "id": kb_id, "resource": "knowledge_base"}
            )

        if method == "GET" and path.endswith("/documents"):
            kb_id = path.split("/")[-2]
            docs = self.docs.get(kb_id, [])
            return FakeUIResponse(
                json_data={
                    "knowledge_base_id": kb_id,
                    "total": len(docs),
                    "documents": docs,
                }
            )

        if method == "POST" and path.endswith("/documents"):
            kb_id = path.split("/")[-2]
            files = kwargs.get("files") or []
            created = []
            for _field, file_tuple in files:
                fname = file_tuple[0]
                doc = self.seed_doc(
                    kb_id, f"doc-{len(self.docs.get(kb_id, [])) + 1}", fname
                )
                created.append(doc)
            return FakeUIResponse(
                status_code=201,
                json_data={
                    "knowledge_base_id": kb_id,
                    "uploaded": len(created),
                    "documents": created,
                },
            )

        if method == "DELETE" and "/documents/" in path:
            parts = path.split("/")
            kb_id, doc_id = parts[-3], parts[-1]
            self.docs[kb_id] = [
                d for d in self.docs.get(kb_id, []) if d["id"] != doc_id
            ]
            return FakeUIResponse(
                json_data={"deleted": True, "id": doc_id, "resource": "document"}
            )

        if method == "POST" and path.endswith("/reindex"):
            kb_id = path.split("/")[-2]
            docs = self.docs.get(kb_id, [])
            return FakeUIResponse(
                json_data={
                    "knowledge_base_id": kb_id,
                    "total": len(docs),
                    "documents": docs,
                }
            )

        if method == "POST" and path.endswith("/reprocess"):
            parts = path.split("/")
            kb_id, doc_id = parts[-4], parts[-2]
            doc = next(d for d in self.docs[kb_id] if d["id"] == doc_id)
            return FakeUIResponse(json_data=doc)

        if method == "POST" and path.endswith("/retry"):
            parts = path.split("/")
            kb_id, doc_id = parts[-4], parts[-2]
            doc = next(d for d in self.docs[kb_id] if d["id"] == doc_id)
            doc["status"] = "ready"
            doc["error_message"] = None
            return FakeUIResponse(json_data=doc)

        if method == "POST" and path.endswith("/documents/retry-failed"):
            kb_id = path.split("/")[-3]
            retried = []
            for doc in self.docs.get(kb_id, []):
                if doc.get("status") == "failed":
                    doc["status"] = "ready"
                    doc["error_message"] = None
                    retried.append(doc)
            return FakeUIResponse(
                json_data={
                    "knowledge_base_id": kb_id,
                    "total": len(retried),
                    "documents": retried,
                }
            )

        if method == "POST" and path.endswith("/summarize"):
            parts = path.split("/")
            kb_id, doc_id = parts[-4], parts[-2]
            return FakeUIResponse(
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
            return FakeUIResponse(
                json_data={
                    "data": {"title": "Platform Guide", "key_points": ["Hybrid RAG"]}
                }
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
            return FakeUIResponse(
                json_data={
                    "knowledge_base_id": kb_id,
                    "query": payload.get("query", ""),
                    "results": [chunk],
                    "total_found": 1,
                }
            )

        if method == "GET" and path == "/api/v1/agents":
            return FakeUIResponse(
                json_data={
                    "total": len(self.agents),
                    "agents": list(self.agents.values()),
                }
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
            return FakeUIResponse(status_code=201, json_data=agent)

        if method == "PATCH" and path.startswith("/api/v1/agents/"):
            aid = path.split("/")[-1]
            agent = self.agents[aid]
            payload = kwargs.get("json") or {}
            for key, val in payload.items():
                if val is not None:
                    agent[key] = val
            return FakeUIResponse(json_data=agent)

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
            return FakeUIResponse(
                json_data={"total": len(convs), "conversations": convs}
            )

        if method == "GET" and path.startswith("/api/v1/conversations/"):
            cid = path.split("/")[-1]
            return FakeUIResponse(json_data=self.conversations[cid])

        if method == "POST" and path.endswith("/chat"):
            payload = kwargs.get("json") or {}
            cid = (
                payload.get("conversation_id")
                or f"conv-{len(self.conversations) + 1}"
            )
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
            usage = {
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "total_tokens": 150,
            }
            self.conversations[cid] = {
                "conversation_id": cid,
                "knowledge_base_id": "kb-1",
                "agent_id": None,
                "title": user_text[:60],
                "created_at": "2026-12-24T10:15:00",
                "updated_at": "2026-12-24T10:15:00",
                "messages": [
                    {
                        "id": "m1",
                        "role": "user",
                        "content": user_text,
                        "created_at": "2026-12-24T10:15:00",
                        "metadata": {},
                    },
                    {
                        "id": "m2",
                        "role": "assistant",
                        "content": answer,
                        "created_at": "2026-12-24T10:15:01",
                        "metadata": {
                            "sources": sources,
                            "usage": usage,
                            "provider": "openai",
                            "model": "gpt-3.5-turbo",
                        },
                    },
                ],
            }
            return FakeUIResponse(
                json_data={
                    "message": {"role": "assistant", "content": answer},
                    "conversation_id": cid,
                    "knowledge_base_id": "kb-1",
                    "sources": sources,
                    "usage": usage,
                }
            )

        return FakeUIResponse(
            status_code=404, json_data={"detail": f"Unhandled {method} {path}"}
        )

    def handle_post(self, url: str, **kwargs: Any) -> FakeUIResponse:
        if kwargs.get("stream"):
            self.requests_log.append(("POST_STREAM", url))
            resp = self.handle_request("POST", url, **kwargs)
            data = resp.json()
            answer = data["message"]["content"]
            cid = data["conversation_id"]
            lines = [
                "data: "
                + json.dumps({"delta": answer[:12], "conversation_id": cid, "done": False}),
                "data: "
                + json.dumps({"delta": answer[12:], "conversation_id": cid, "done": False}),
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
            return FakeUIResponse(lines=lines)
        return self.handle_request("POST", url, **kwargs)


_FakeBackend = FakeUIBackend


def install_backend(monkeypatch: pytest.MonkeyPatch, backend: FakeUIBackend) -> None:
    """Patch requests methods so Streamlit UI tests run against FakeUIBackend offline."""
    monkeypatch.setattr(requests, "get", backend.handle_get)
    monkeypatch.setattr(requests, "request", backend.handle_request)
    monkeypatch.setattr(requests, "post", backend.handle_post)


_install_backend = install_backend
