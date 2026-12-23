"""Centralized logging configuration and log-safe URL redaction helpers."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import IO, Optional, Union

from sqlalchemy.engine import make_url

DEFAULT_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
PACKAGE_LOGGER_NAME = "doc_intelligence"

_PASSWORD_URL_RE = re.compile(r"(://[^:/?#\s]+:)([^@/?#\s]+)(@)")


class JsonLogFormatter(logging.Formatter):
    """Structured JSON formatter for machine-readable log output."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _resolve_level(level: Union[int, str]) -> int:
    if isinstance(level, int):
        return level
    name = str(level).strip().upper()
    resolved = logging.getLevelName(name)
    if isinstance(resolved, int):
        return resolved
    return logging.INFO


def _build_formatter(
    log_format: str = "text", fmt: Optional[str] = None
) -> logging.Formatter:
    if log_format.strip().lower() == "json":
        return JsonLogFormatter()
    return logging.Formatter(fmt or DEFAULT_LOG_FORMAT)


def _upsert_managed_handler(
    target_logger: logging.Logger,
    *,
    level_int: int,
    formatter: logging.Formatter,
    stream: Optional[IO[str]] = None,
) -> None:
    target_logger.setLevel(level_int)
    for handler in target_logger.handlers:
        if getattr(handler, "_doc_intel_managed", False):
            handler.setLevel(level_int)
            handler.setFormatter(formatter)
            return

    handler = logging.StreamHandler(stream)
    handler.setLevel(level_int)
    handler.setFormatter(formatter)
    setattr(handler, "_doc_intel_managed", True)
    target_logger.addHandler(handler)


def configure_logging(
    level: Union[int, str] = "INFO",
    *,
    fmt: Optional[str] = None,
    log_format: str = "text",
    stream: Optional[IO[str]] = None,
    configure_root: bool = False,
    logger_name: str = PACKAGE_LOGGER_NAME,
) -> logging.Logger:
    """
    Configure logging for ``doc_intelligence`` (or application root when ``configure_root=True``).

    Idempotent: repeated calls update level/formatter on the managed handler without
    stacking duplicate stream handlers.
    """
    level_int = _resolve_level(level)
    formatter = _build_formatter(log_format=log_format, fmt=fmt)

    pkg_logger = logging.getLogger(logger_name)
    if configure_root:
        root_logger = logging.getLogger()
        _upsert_managed_handler(
            root_logger, level_int=level_int, formatter=formatter, stream=stream
        )
        pkg_logger.setLevel(level_int)
        # Ensure records propagate cleanly to root without duplicate emissions
        for h in list(pkg_logger.handlers):
            if getattr(h, "_doc_intel_managed", False):
                pkg_logger.removeHandler(h)
        pkg_logger.propagate = True
        return pkg_logger

    _upsert_managed_handler(
        pkg_logger, level_int=level_int, formatter=formatter, stream=stream
    )
    pkg_logger.propagate = False
    return pkg_logger


def get_logger(name: str) -> logging.Logger:
    """Return a standard module logger."""
    return logging.getLogger(name)


def redact_database_url(database_url: str) -> str:
    """Return a database URL with password credentials masked for safe logging."""
    if not database_url:
        return ""
    try:
        return make_url(database_url).render_as_string(hide_password=True)
    except Exception:
        return _PASSWORD_URL_RE.sub(r"\1***\3", database_url)
