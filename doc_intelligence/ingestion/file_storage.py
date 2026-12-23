"""Local disk storage helper for uploaded document source files."""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _safe_filename(filename: str) -> str:
    """Sanitize a filename while preserving extension."""
    base = Path(filename).name
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return sanitized or "document"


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
        """Persist raw document bytes and return the stored file path."""
        if self.base_dir is None:
            return f"memory://{knowledge_base_id}/{document_id}/{filename}"

        kb_dir = self.base_dir / knowledge_base_id
        kb_dir.mkdir(parents=True, exist_ok=True)
        dest = kb_dir / f"{document_id}_{_safe_filename(filename)}"
        dest.write_bytes(data)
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
        kb_dir = self.base_dir / knowledge_base_id
        if kb_dir.exists() and kb_dir.is_dir():
            shutil.rmtree(kb_dir, ignore_errors=True)
