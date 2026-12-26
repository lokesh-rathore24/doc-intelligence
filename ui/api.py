"""HTTP & SSE client helpers for communicating with the Document Intelligence API."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple

import requests
import streamlit as st

from doc_intelligence import get_logger

logger = get_logger(__name__)

SUPPORTED_UPLOAD_EXTENSIONS: Tuple[str, ...] = (
    "pdf",
    "md",
    "markdown",
    "txt",
    "csv",
    "json",
    "log",
    "rst",
    "yaml",
    "yml",
    "html",
    "htm",
    "docx",
    "png",
    "jpg",
    "jpeg",
    "webp",
)

DEFAULT_PROVIDER_MODELS: Dict[str, Dict[str, str]] = {
    "openai": {
        "llm": "gpt-4o-mini",
        "embedding": "text-embedding-3-small",
    },
    "gemini": {
        "llm": "gemini-3.5-flash-lite",
        "embedding": "gemini-embedding-001",
    },
    "anthropic": {
        "llm": "claude-sonnet-4-20250514",
        "embedding": "text-embedding-3-small",
    },
}


def _auth_headers() -> Dict[str, str]:
    api_key = ""
    try:
        api_key = str(st.session_state.get("api_key") or "").strip()
    except Exception:
        api_key = ""
    if not api_key:
        api_key = os.getenv("DOC_INTEL_API_KEY", "").strip()
    return {"X-API-Key": api_key} if api_key else {}


def _extract_error_detail(exc: requests.exceptions.RequestException) -> str:
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            body = resp.json()
            if isinstance(body, dict) and body.get("detail"):
                return str(body["detail"])
        except Exception:
            pass
        if resp.text:
            return resp.text[:400]
    return str(exc)


def check_health(
    base_url: str, *, timeout: float = 2.5
) -> Tuple[bool, Dict[str, Any], Optional[str]]:
    """Probe the backend /health endpoint without emitting noisy UI errors."""
    url = f"{base_url.rstrip('/')}/health"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        data = resp.json() if resp.content else {}
        return True, data, None
    except requests.exceptions.RequestException as exc:
        return False, {}, _extract_error_detail(exc)


def api_request(
    base_url: str,
    method: str,
    path: str,
    *,
    timeout: int = 30,
    show_error: bool = True,
    **kwargs: Any,
) -> Optional[Any]:
    """Perform an API request and return parsed JSON (or None on error)."""
    url = f"{base_url.rstrip('/')}{path}"
    headers = dict(_auth_headers())
    if "headers" in kwargs and kwargs["headers"]:
        headers.update(kwargs.pop("headers"))
    try:
        resp = requests.request(
            method, url, timeout=timeout, headers=headers or None, **kwargs
        )
        resp.raise_for_status()
        if resp.content:
            return resp.json()
        return {}
    except requests.exceptions.RequestException as exc:
        detail = _extract_error_detail(exc)
        logger.error("API request failed (%s %s): %s", method, path, detail)
        if show_error:
            st.error(f"API error: {detail}")
        return None


def stream_chat_events(
    base_url: str, path: str, payload: Dict[str, Any]
) -> Iterator[str]:
    """Yield text deltas from SSE stream and store final metadata in session_state."""
    url = f"{base_url.rstrip('/')}{path}"
    st.session_state._last_stream_meta = {}
    headers = _auth_headers() or None
    with requests.post(
        url, json=payload, stream=True, timeout=180, headers=headers
    ) as resp:
        try:
            resp.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            detail = _extract_error_detail(exc)
            raise RuntimeError(detail) from exc

        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data: "):
                continue
            chunk = json.loads(raw_line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            if chunk.get("delta"):
                yield chunk["delta"]
            if chunk.get("done"):
                st.session_state._last_stream_meta = chunk


def list_knowledge_bases(
    base_url: str, *, show_error: bool = True
) -> List[Dict[str, Any]]:
    data = api_request(
        base_url, "GET", "/api/v1/knowledge-bases", show_error=show_error
    )
    return data.get("knowledge_bases", []) if data else []


def list_agents(
    base_url: str,
    *,
    knowledge_base_id: Optional[str] = None,
    show_error: bool = True,
) -> List[Dict[str, Any]]:
    params = {"knowledge_base_id": knowledge_base_id} if knowledge_base_id else None
    data = api_request(
        base_url, "GET", "/api/v1/agents", params=params, show_error=show_error
    )
    return data.get("agents", []) if data else []


def list_documents(
    base_url: str, kb_id: str, *, show_error: bool = True
) -> List[Dict[str, Any]]:
    data = api_request(
        base_url,
        "GET",
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        show_error=show_error,
    )
    return data.get("documents", []) if data else []


def list_conversations(
    base_url: str, list_path: str, *, show_error: bool = False
) -> List[Dict[str, Any]]:
    data = api_request(base_url, "GET", list_path, show_error=show_error)
    return data.get("conversations", []) if data else []
