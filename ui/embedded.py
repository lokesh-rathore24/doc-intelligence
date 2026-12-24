"""Embedded FastAPI launcher and Streamlit secrets environment bridge."""

from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st

from doc_intelligence import get_logger

logger = get_logger(__name__)

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def sync_secrets_to_env() -> None:
    """Copy top-level Streamlit secrets into os.environ without overriding explicit env vars."""
    if not hasattr(st, "secrets"):
        return
    try:
        items = dict(st.secrets)
    except Exception:
        return

    def _export(key: str, val: Any) -> None:
        if isinstance(val, bool):
            os.environ.setdefault(key, "true" if val else "false")
        elif isinstance(val, (str, int, float)):
            os.environ.setdefault(key, str(val))

    for key, val in items.items():
        if isinstance(val, Mapping) and str(key).lower() in ("env", "environment"):
            for sub_k, sub_v in val.items():
                _export(str(sub_k), sub_v)
        else:
            _export(str(key), val)


def is_streamlit_cloud() -> bool:
    """Detect whether the app is running inside Streamlit Community Cloud."""
    if os.getenv("STREAMLIT_SHARING_MODE") or os.getenv("IS_STREAMLIT_CLOUD"):
        return True
    return Path("/mount/src").exists()


def should_auto_start_embedded_api() -> bool:
    """Return True if embedded FastAPI mode is requested or running on Streamlit Cloud."""
    raw = os.getenv("DOC_INTEL_EMBEDDED_API", "auto").strip().lower()
    if raw in _TRUTHY:
        return True
    if raw in _FALSY:
        return False
    return is_streamlit_cloud() and not bool(os.getenv("DOC_INTEL_API_URL"))


def _is_health_ready(url: str, timeout: float = 0.8) -> bool:
    try:
        resp = requests.get(f"{url.rstrip('/')}/health", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def _pick_free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@st.cache_resource(show_spinner="Starting Document Intelligence API...")
def _start_embedded_uvicorn(port: int) -> Dict[str, Any]:
    """Start FastAPI (app.main:app) once in a background daemon thread."""
    import uvicorn
    from app.main import app as fastapi_app

    class _ThreadSafeServer(uvicorn.Server):
        def install_signal_handlers(self) -> None:
            return None

    url = f"http://127.0.0.1:{port}"
    config = uvicorn.Config(
        fastapi_app,
        host="127.0.0.1",
        port=port,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
        lifespan="on",
    )
    server = _ThreadSafeServer(config)
    errors: List[BaseException] = []

    def _run() -> None:
        try:
            server.run()
        except BaseException as exc:  # pragma: no cover - defensive guard
            errors.append(exc)
            logger.error("Embedded FastAPI server crashed: %s", exc, exc_info=True)

    thread = threading.Thread(
        target=_run,
        name="doc-intel-embedded-api",
        daemon=True,
    )
    thread.start()

    deadline = time.monotonic() + float(
        os.getenv("DOC_INTEL_EMBEDDED_STARTUP_TIMEOUT", "60")
    )
    while time.monotonic() < deadline:
        if errors:
            raise RuntimeError(f"Embedded API failed to start: {errors[0]}")
        if not thread.is_alive():
            raise RuntimeError("Embedded API thread exited unexpectedly during startup.")
        if _is_health_ready(url):
            logger.info("Embedded FastAPI server ready at %s", url)
            return {"url": url, "port": port, "thread": thread, "server": server}
        time.sleep(0.15)

    raise RuntimeError(f"Timed out waiting for embedded API at {url}/health")


def ensure_embedded_api() -> Tuple[Optional[str], Optional[str]]:
    """
    Ensure an embedded FastAPI backend is running on localhost.

    Returns ``(api_url, error_message)``.
    """
    preferred_raw = os.getenv("DOC_INTEL_EMBEDDED_PORT", "8000")
    try:
        preferred = int(preferred_raw)
    except ValueError:
        preferred = 8000

    preferred_url = f"http://127.0.0.1:{preferred}"
    if _is_health_ready(preferred_url):
        return preferred_url, None

    port = _pick_free_port(preferred)
    try:
        info = _start_embedded_uvicorn(port)
        return str(info["url"]), None
    except Exception as exc:
        logger.error("Failed to start embedded FastAPI server: %s", exc, exc_info=True)
        return None, str(exc)
