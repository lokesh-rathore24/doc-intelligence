"""Theme-aware CSS styles, safe HTML helpers, and display formatters."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional, Tuple

import streamlit as st

STUDIO_CSS = """
<style>
/* Tighter, intentional layout spacing */
.block-container {
    padding-top: 1.75rem !important;
    padding-bottom: 3rem !important;
    max-width: 1200px;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.15rem !important;
}

/* Studio Brand Header in Sidebar */
.di-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.15rem 0 0.45rem 0;
}
.di-brand-icon {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.95rem;
    letter-spacing: -0.02em;
    flex-shrink: 0;
    box-shadow: 0 2px 6px rgba(79, 70, 229, 0.25);
}
.di-brand-title {
    font-size: 1.02rem;
    font-weight: 700;
    line-height: 1.2;
    color: var(--text-color);
    margin: 0;
}
.di-brand-sub {
    font-size: 0.74rem;
    opacity: 0.68;
    color: var(--text-color);
    margin: 0;
}

/* Status Pill */
.di-status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.45rem;
    padding: 0.45rem 0.65rem;
    border-radius: 8px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.06);
    font-size: 0.78rem;
    margin-bottom: 0.5rem;
    white-space: nowrap;
}
.di-status-label {
    display: inline-flex;
    align-items: center;
    font-weight: 600;
    flex-shrink: 0;
}
.di-status-host {
    opacity: 0.66;
    font-size: 0.72rem;
    overflow: hidden;
    text-overflow: ellipsis;
    min-width: 0;
}
.di-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 0.4rem;
    flex-shrink: 0;
}
.di-dot-ok {
    background-color: #10B981;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.18);
}
.di-dot-err {
    background-color: #EF4444;
    box-shadow: 0 0 0 3px rgba(239, 68, 68, 0.18);
}

/* Sidebar Section Labels */
.di-nav-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    opacity: 0.62;
    color: var(--text-color);
    margin: 0.65rem 0 0.35rem 0;
}

/* Context / Page Hero Banner */
.di-banner {
    padding: 1.05rem 1.25rem;
    border-radius: 14px;
    border: 1px solid rgba(79, 70, 229, 0.16);
    border-top: 3px solid #4F46E5;
    background: linear-gradient(135deg, rgba(79, 70, 229, 0.06) 0%, var(--secondary-background-color) 70%);
    margin-bottom: 0.95rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}
.di-banner-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
}
.di-banner-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--text-color);
    margin: 0;
    line-height: 1.3;
}
.di-banner-desc {
    font-size: 0.88rem;
    opacity: 0.78;
    color: var(--text-color);
    margin: 0.35rem 0 0 0;
    line-height: 1.45;
}
.di-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.6rem;
}

/* Inline Badges */
.di-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.28rem;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 500;
    line-height: 1.35;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.08);
    color: var(--text-color);
    white-space: nowrap;
}
.di-pill-indigo {
    background: rgba(79, 70, 229, 0.11);
    border-color: rgba(79, 70, 229, 0.28);
    color: #4F46E5;
}
.di-pill-emerald {
    background: rgba(16, 185, 129, 0.12);
    border-color: rgba(16, 185, 129, 0.30);
    color: #059669;
}
.di-pill-amber {
    background: rgba(245, 158, 11, 0.13);
    border-color: rgba(245, 158, 11, 0.32);
    color: #D97706;
}
.di-pill-red {
    background: rgba(239, 68, 68, 0.12);
    border-color: rgba(239, 68, 68, 0.30);
    color: #DC2626;
}
.di-pill-slate {
    background: rgba(100, 116, 139, 0.12);
    border-color: rgba(100, 116, 139, 0.26);
    color: var(--text-color);
}

/* Cards & Citations */
.di-card {
    padding: 0.95rem 1.05rem;
    border-radius: 10px;
    border: 1px solid rgba(128, 128, 128, 0.20);
    background: var(--secondary-background-color);
    margin-bottom: 0.65rem;
}
.di-card-title {
    font-size: 1rem;
    font-weight: 600;
    color: var(--text-color);
    margin: 0 0 0.25rem 0;
}
.di-card-sub {
    font-size: 0.84rem;
    opacity: 0.78;
    color: var(--text-color);
    margin: 0 0 0.55rem 0;
    min-height: 2.4rem;
    line-height: 1.4;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

.di-citation {
    padding: 0.72rem 0.9rem;
    border-radius: 8px;
    border: 1px solid rgba(128, 128, 128, 0.20);
    border-left: 3px solid #4F46E5;
    background: rgba(128, 128, 128, 0.04);
    margin-bottom: 0.55rem;
}
.di-citation-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    margin-bottom: 0.35rem;
}
.di-citation-title {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--text-color);
}
.di-citation-text {
    font-size: 0.84rem;
    line-height: 1.55;
    opacity: 0.90;
    color: var(--text-color);
    white-space: pre-wrap;
    word-break: break-word;
    margin: 0.2rem 0 0.45rem 0;
}

.di-usage-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
    margin-top: 0.35rem;
    font-size: 0.74rem;
    opacity: 0.76;
    color: var(--text-color);
}

/* Empty State */
.di-empty {
    text-align: center;
    padding: 2.1rem 1.4rem;
    border-radius: 12px;
    border: 1px dashed rgba(128, 128, 128, 0.32);
    background: rgba(128, 128, 128, 0.03);
    margin: 0.75rem 0 1rem 0;
}
.di-empty-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--text-color);
    margin: 0 0 0.35rem 0;
}
.di-empty-body {
    font-size: 0.88rem;
    opacity: 0.76;
    color: var(--text-color);
    max-width: 560px;
    margin: 0 auto;
    line-height: 1.5;
}

/* Metric Mini Grid */
.di-metric-card {
    padding: 0.8rem 0.95rem;
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.20);
    background: var(--secondary-background-color);
    transition: border-color 0.15s ease, transform 0.15s ease;
}
.di-metric-card:hover {
    border-color: rgba(79, 70, 229, 0.40);
}
.di-hero {
    padding: 1.35rem 1.45rem;
    border-radius: 16px;
    border: 1px solid rgba(79, 70, 229, 0.20);
    background: linear-gradient(135deg, rgba(79, 70, 229, 0.09) 0%, rgba(16, 185, 129, 0.06) 100%);
    margin-bottom: 1rem;
}
.di-hero-kicker {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #4F46E5;
    margin-bottom: 0.25rem;
}
.di-hero-title {
    font-size: 1.45rem;
    font-weight: 700;
    color: var(--text-color);
    margin: 0 0 0.35rem 0;
}
.di-hero-sub {
    font-size: 0.92rem;
    opacity: 0.82;
    color: var(--text-color);
    margin: 0;
    line-height: 1.5;
}
.di-step-card {
    padding: 0.85rem 1rem;
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.20);
    background: var(--secondary-background-color);
    height: 100%;
}
.di-step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 22px;
    border-radius: 999px;
    background: #4F46E5;
    color: #FFFFFF;
    font-size: 0.74rem;
    font-weight: 700;
    margin-right: 0.4rem;
}
.di-step-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text-color);
}
.di-step-body {
    font-size: 0.82rem;
    opacity: 0.78;
    color: var(--text-color);
    margin-top: 0.35rem;
    line-height: 1.45;
}
.di-metric-label {
    font-size: 0.74rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    opacity: 0.68;
    color: var(--text-color);
}
.di-metric-value {
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--text-color);
    line-height: 1.25;
    margin-top: 0.15rem;
}

/* Cleaner sidebar buttons */
section[data-testid="stSidebar"] button {
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] button p {
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}
</style>
"""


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
