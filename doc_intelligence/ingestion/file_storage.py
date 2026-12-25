"""Local disk storage helper for uploaded document source files."""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from doc_intelligence.exceptions import ValidationError

logger = logging.getLogger(__name__)


def _safe_filename(filename: str, max_bytes: int = 180) -> str:
    """Sanitize a filename while preserving extension and respecting NAME_MAX."""
    p = Path(filename)
    ext = re.sub(r"[^A-Za-z0-9._-]+", "", p.suffix)[:20]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", p.stem).strip("._") or "document"
    allow_stem = max(1, max_bytes - len(ext))
    trimmed = stem.encode("utf-8")[:allow_stem].decode("utf-8", errors="ignore")
    return f"{trimmed}{ext}" or "document"


def _resolve_under_root(root: Path, *parts: str) -> Path:
    resolved_root = root.resolve()
    candidate = resolved_root.joinpath(*parts).resolve()
    if resolved_root not in candidate.parents:
        raise ValidationError("Storage path escapes configured storage_dir")
    return candidate


class LocalFileStorage:
    """Stores uploaded document bytes scoped per knowledge base directory."""

    def __init__(self, base_dir: Optional[str]) -> None:
        self.base_dir = Path(base_dir).expanduser() if base_dir else None

    @property
    def enabled(self) -> bool:
        return self.base_dir is not None

    def save_bytes(
        self, knowledge_base_id: str, document_id: str, filename: str, data: bytes
    ) -> str:
        """Persist raw document bytes atomically and return the stored file path."""
        if self.base_dir is None:
            return f"memory://{knowledge_base_id}/{document_id}/{filename}"

        kb_dir = _resolve_under_root(self.base_dir, knowledge_base_id)
        kb_dir.mkdir(parents=True, exist_ok=True)
        safe_doc = re.sub(r"[^A-Za-z0-9._-]+", "_", str(document_id)).strip("._") or "doc"
        # Reserve space for '<doc_id>_' within 255-byte NAME_MAX
        max_name_len = max(16, 250 - len(safe_doc) - 1)
        dest = _resolve_under_root(
            kb_dir, f"{safe_doc}_{_safe_filename(filename, max_bytes=max_name_len)}"
        )
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(kb_dir))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp_name, dest)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return str(dest)

    def delete_file(self, file_path: Optional[str]) -> None:
        """Delete a stored document file if it resides under base_dir."""
        if not file_path or self.base_dir is None or file_path.startswith("memory://"):
            return
        try:
            target = Path(file_path).resolve()
            root = self.base_dir.resolve()
            if root in target.parents and target.is_file():
                target.unlink()
        except Exception as exc:
            logger.warning("Failed to remove stored file %s: %s", file_path, exc)

    def delete_kb_dir(self, knowledge_base_id: str) -> None:
        """Delete the storage directory for a deleted knowledge base."""
        if self.base_dir is None:
            return
        kb_dir = _resolve_under_root(self.base_dir, knowledge_base_id)
        if kb_dir.exists() and kb_dir.is_dir():
            shutil.rmtree(kb_dir, ignore_errors=True)
