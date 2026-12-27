"""Theme-aware CSS styles, safe HTML helpers, and display formatters."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional, Tuple

import streamlit as st

from ui.theme import STUDIO_CSS

__all__ = [
    "STUDIO_CSS",
    "escape_html",
    "format_bytes",
    "format_timestamp",
    "inject_styles",
    "json_loads_strict",
    "parse_json_object",
    "pill_html",
    "render_banner",
    "render_empty_state",
    "render_metric_row",
    "score_variant",
    "status_variant",
]


def inject_styles() -> None:
    """Inject studio CSS once per script run."""
    st.markdown(STUDIO_CSS, unsafe_allow_html=True)


def escape_html(value: Any) -> str:
    """Safely escape arbitrary text for HTML rendering."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def pill_html(text: str, variant: str = "slate") -> str:
    """Build a safe HTML pill badge."""
    allowed = {"indigo", "emerald", "amber", "red", "slate"}
    cls = variant if variant in allowed else "slate"
    return f'<span class="di-pill di-pill-{cls}">{escape_html(text)}</span>'


def score_variant(score: Optional[float]) -> str:
    """Map a similarity score in [0, 1] to a semantic color variant."""
    if score is None:
        return "slate"
    if score >= 0.70:
        return "emerald"
    if score >= 0.45:
        return "indigo"
    return "amber"


def status_variant(status: Optional[str]) -> str:
    """Map document status to a semantic badge variant."""
    normalized = (status or "").strip().lower()
    if normalized == "ready":
        return "emerald"
    if normalized in ("pending", "processing"):
        return "amber"
    if normalized == "failed":
        return "red"
    return "slate"


def format_bytes(num_bytes: Optional[int]) -> str:
    """Format byte counts into human-readable units."""
    if num_bytes is None:
        return "—"
    size = float(max(0, int(num_bytes)))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{int(num_bytes)} B"


def format_timestamp(raw_ts: Optional[str]) -> str:
    """Format ISO timestamp strings into compact local/readable timestamps."""
    if not raw_ts:
        return "—"
    try:
        cleaned = raw_ts.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        delta = now - dt
        seconds = int(delta.total_seconds())
        if 0 <= seconds < 60:
            return "just now"
        if 60 <= seconds < 3600:
            return f"{seconds // 60}m ago"
        if 3600 <= seconds < 86400:
            return f"{seconds // 3600}h ago"
        if 86400 <= seconds < 7 * 86400:
            return f"{seconds // 86400}d ago"
        return dt.strftime("%b %d, %Y")
    except Exception:
        return str(raw_ts)[:16]


def render_banner(
    title: str,
    *,
    subtitle: Optional[str] = None,
    pills: Optional[Iterable[Tuple[str, str]]] = None,
) -> None:
    """Render a clean context header card."""
    pills_html = ""
    if pills:
        rendered = "".join(pill_html(label, variant) for label, variant in pills)
        pills_html = f'<div class="di-pills">{rendered}</div>'

    desc_html = (
        f'<p class="di-banner-desc">{escape_html(subtitle)}</p>'
        if subtitle
        else ""
    )
    st.markdown(
        f"""
        <div class="di-banner">
            <div class="di-banner-top">
                <h2 class="di-banner-title">{escape_html(title)}</h2>
            </div>
            {desc_html}
            {pills_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, body: str) -> None:
    """Render a structured empty state panel."""
    st.markdown(
        f"""
        <div class="di-empty">
            <div class="di-empty-title">{escape_html(title)}</div>
            <div class="di-empty-body">{escape_html(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_row(items: Iterable[Tuple[str, Any]]) -> None:
    """Render a crisp row of metric cards."""
    entries = list(items)
    if not entries:
        return
    cols = st.columns(len(entries))
    for col, (label, val) in zip(cols, entries):
        col.markdown(
            f"""
            <div class="di-metric-card">
                <div class="di-metric-label">{escape_html(label)}</div>
                <div class="di-metric-value">{escape_html(val)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def parse_json_object(raw_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse optional JSON object input, returning (parsed_dict, error_message)."""
    stripped = (raw_text or "").strip()
    if not stripped:
        return None, None
    try:
        parsed = json_loads_strict(stripped)
    except ValueError as exc:
        return None, str(exc)
    if not isinstance(parsed, dict):
        return None, "Must be a JSON object (e.g. {\"team\": \"platform\"})."
    return parsed, None


def json_loads_strict(raw_text: str) -> Any:
    """Parse JSON string with helpful ValueError."""
    import json

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc.msg} (line {exc.lineno}, col {exc.colno})") from exc
