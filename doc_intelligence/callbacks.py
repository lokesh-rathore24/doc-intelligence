"""Observability callbacks and latency telemetry helpers."""

from __future__ import annotations

import inspect
import logging
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


class CallbackHandler:
    """Base observability hook interface (methods may be sync or async)."""

    def on_retrieval_start(
        self, *, kb_ids: list[str], query: str, search_mode: str
    ) -> Any:
        return None

    def on_retrieval_end(
        self,
        *,
        kb_ids: list[str],
        query: str,
        result_count: int,
        latency_ms: float,
    ) -> Any:
        return None

    def on_llm_start(
        self, *, provider: str, model: str, message_count: int
    ) -> Any:
        return None

    def on_llm_end(
        self,
        *,
        provider: str,
        model: str,
        usage: Optional[Dict[str, int]],
        latency_ms: float,
    ) -> Any:
        return None

    def on_llm_error(
        self,
        *,
        provider: str,
        model: str,
        error: Exception,
    ) -> Any:
        return None

    def on_ingestion_end(
        self,
        *,
        kb_id: str,
        document_id: str,
        filename: str,
        chunk_count: int,
        status: str,
    ) -> Any:
        return None


async def emit_callback(
    handler: Optional[CallbackHandler],
    method_name: str,
    **kwargs: Any,
) -> None:
    """Invoke a callback hook safely (supporting both sync and async handlers)."""
    if handler is None:
        return
    fn: Optional[Callable[..., Any]] = getattr(handler, method_name, None)
    if not callable(fn):
        return
    try:
        res = fn(**kwargs)
        if inspect.isawaitable(res):
            await res
    except Exception as exc:
        logger.warning(
            "Callback '%s' raised and was ignored: %s",
            method_name,
            exc,
            exc_info=True,
        )
