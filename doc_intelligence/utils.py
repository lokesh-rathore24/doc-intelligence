"""Shared internal utility helpers for Document Intelligence."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.\-]*")


def utc_now() -> datetime:
    """Return current UTC timestamp as a naive datetime compatible with portable SQLAlchemy DateTime columns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def tokenize(text: str) -> List[str]:
    """Tokenize text preserving identifiers, codes, and hyphenated terms."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def matches_metadata_filter(actual: Any, expected: Any) -> bool:
    """Evaluate scalar, collection, or operator-dict ($in, $nin, $gte, $lte, $gt, $lt, $ne, $contains) filters."""
    if isinstance(expected, dict):
        for op, target in expected.items():
            if op == "$in":
                if actual not in target:
                    return False
            elif op == "$nin":
                if actual in target:
                    return False
            elif op == "$ne":
                if actual == target:
                    return False
            elif op == "$eq":
                if actual != target:
                    return False
            elif op == "$gt":
                if actual is None or not (actual > target):
                    return False
            elif op == "$gte":
                if actual is None or not (actual >= target):
                    return False
            elif op == "$lt":
                if actual is None or not (actual < target):
                    return False
            elif op == "$lte":
                if actual is None or not (actual <= target):
                    return False
            elif op == "$contains":
                if actual is None:
                    return False
                if isinstance(actual, (list, tuple, set)):
                    if target not in actual:
                        return False
                elif str(target).lower() not in str(actual).lower():
                    return False
            else:
                if actual != expected:
                    return False
        return True

    if isinstance(expected, (list, tuple, set)):
        return actual in expected
    return actual == expected


def chunk_matches_filters(
    chunk: Any, doc_filename: Optional[str], filters: Dict[str, Any]
) -> bool:
    """Check whether a Chunk ORM object satisfies metadata and document filters."""
    meta = chunk.meta_data or {}

    for key, expected in filters.items():
        if expected is None:
            continue
        if key == "document_id":
            if not matches_metadata_filter(chunk.document_id, expected):
                return False
        elif key == "document_ids":
            if chunk.document_id not in expected:
                return False
        elif key in ("filename", "document_filename"):
            if not matches_metadata_filter(doc_filename, expected):
                return False
        elif key == "chunk_index":
            if not matches_metadata_filter(chunk.chunk_index, expected):
                return False
        else:
            if key not in meta or not matches_metadata_filter(meta.get(key), expected):
                return False
    return True

