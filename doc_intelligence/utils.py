"""Shared internal utility helpers for Document Intelligence."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from doc_intelligence.exceptions import ValidationError

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.\-]*")
_VALID_FILTER_OPS = frozenset(
    {"$in", "$nin", "$ne", "$eq", "$gt", "$gte", "$lt", "$lte", "$contains"}
)

# Sentinel distinguishing "omitted" from explicit None in partial updates
UNSET: Any = object()


def utc_now() -> datetime:
    """Return current UTC timestamp as a naive datetime compatible with portable SQLAlchemy DateTime columns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def tokenize(text: str) -> List[str]:
    """Tokenize text preserving identifiers, codes, and hyphenated terms."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def _safe_rel_compare(actual: Any, target: Any, op: str) -> bool:
    if actual is None or target is None:
        return False
    # Prevent bool from comparing numerically with int/float unexpectedly
    if isinstance(actual, bool) != isinstance(target, bool):
        return False
    try:
        if op == "$gt":
            return bool(actual > target)
        if op == "$gte":
            return bool(actual >= target)
        if op == "$lt":
            return bool(actual < target)
        if op == "$lte":
            return bool(actual <= target)
    except TypeError:
        return False
    return False


def matches_metadata_filter(actual: Any, expected: Any) -> bool:
    """Evaluate scalar, collection, or operator-dict ($in, $nin, $gte, $lte, $gt, $lt, $ne, $contains) filters."""
    if isinstance(expected, dict):
        if not expected:
            return actual == {}
        has_ops = any(isinstance(k, str) and k.startswith("$") for k in expected)
        if not has_ops:
            return actual == expected

        for op, target in expected.items():
            if not isinstance(op, str) or not op.startswith("$"):
                raise ValidationError(
                    f"Cannot mix operator keys with non-operator key '{op}' in metadata filter"
                )
            if op not in _VALID_FILTER_OPS:
                raise ValidationError(f"Unsupported metadata filter operator: {op}")

            if op in ("$in", "$nin"):
                if not isinstance(target, (list, tuple, set)):
                    raise ValidationError(
                        f"Metadata filter operator '{op}' requires a list, tuple, or set"
                    )
                in_target = actual in target
                if (op == "$in" and not in_target) or (op == "$nin" and in_target):
                    return False
            elif op == "$ne":
                if actual == target:
                    return False
            elif op == "$eq":
                if actual != target:
                    return False
            elif op in ("$gt", "$gte", "$lt", "$lte"):
                if not _safe_rel_compare(actual, target, op):
                    return False
            elif op == "$contains":
                if actual is None or target is None:
                    return False
                if isinstance(actual, (list, tuple, set)):
                    if target not in actual:
                        return False
                elif isinstance(actual, str):
                    if str(target).lower() not in actual.lower():
                        return False
                else:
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
            if isinstance(expected, (str, bytes)):
                if chunk.document_id != expected:
                    return False
            elif not isinstance(expected, (list, tuple, set)):
                raise ValidationError(
                    "Filter 'document_ids' requires a list, tuple, or set of document IDs"
                )
            elif chunk.document_id not in expected:
                return False
        elif key in ("filename", "document_filename"):
            if not matches_metadata_filter(doc_filename, expected):
                return False
        elif key == "chunk_index":
            if not matches_metadata_filter(chunk.chunk_index, expected):
                return False
        else:
            if not matches_metadata_filter(meta.get(key), expected):
                return False
    return True

