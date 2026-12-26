"""Shared UI components, state helpers, dialogs, and sidebar widgets."""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Optional, Tuple

import streamlit as st

from ui.api import api_request, list_conversations
from ui.styles import (
    escape_html,
    format_timestamp,
    pill_html,
    render_empty_state,
    score_variant,
)

WORKSPACE_NAV: Tuple[Tuple[str, str, str], ...] = (
    ("Chat", ":material/chat:", "Ask questions & stream grounded answers"),
    ("Documents", ":material/description:", "Upload files, paste notes & inspect chunks"),
    ("Search", ":material/search:", "Test semantic retrieval & metadata filters"),
    ("Knowledge Bases", ":material/library_books:", "Create & configure knowledge bases"),
    ("Agents", ":material/smart_toy:", "Build AI agents bound to knowledge bases"),
)


def centered_columns(spec: Any):
    """Create st.columns vertically centered when supported."""
    try:
        if "vertical_alignment" in inspect.signature(st.columns).parameters:
            return st.columns(spec, vertical_alignment="center")
    except (TypeError, ValueError):
        pass
    return st.columns(spec)


def stretch_kwargs(widget_fn: Callable[..., Any]) -> Dict[str, Any]:
    """Return width='stretch' when supported by this Streamlit version, else use_container_width=True."""
    try:
        params = inspect.signature(widget_fn).parameters
        if "width" in params:
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


def icon_kwargs(widget_fn: Callable[..., Any], icon: str) -> Dict[str, Any]:
    """Include icon=... only if the widget supports it in the active Streamlit version."""
    try:
        if "icon" in inspect.signature(widget_fn).parameters:
            return {"icon": icon}
    except (TypeError, ValueError):
        pass
    return {}


def set_flash_toast(message: str, icon: Optional[str] = None) -> None:
    """Queue a toast message to display cleanly after st.rerun()."""
    st.session_state._flash_toast = (message, icon)


def flush_flash_toast() -> None:
    """Display any queued toast message once."""
    pending = st.session_state.pop("_flash_toast", None)
    if pending:
        message, icon = pending
        if hasattr(st, "toast"):
            st.toast(message, icon=icon)


def reset_chat_state() -> None:
    """Clear current conversation state while preserving user preferences."""
    st.session_state.conversation_id = None
    st.session_state.messages = []
    st.session_state.pending_prompt = None


def ensure_session_defaults(default_api_url: str) -> None:
    """Initialize all expected session_state keys safely."""
    defaults: Dict[str, Any] = {
        "api_base_url": default_api_url,
        "active_view": "Chat",
        "chat_mode": "Knowledge Base",
        "selected_kb_id": None,
        "selected_agent_id": None,
        "conversation_id": None,
        "messages": [],
        "pending_prompt": None,
        "editing_kb_id": None,
        "editing_agent_id": None,
        "search_results": None,
        "search_kb_id": None,
        "pending_async_docs": [],
        "show_all_convs": False,
        "chat_stream": True,
        "chat_use_kb": True,
        "chat_temperature": 0.7,
        "chat_limit": 10,
        "chat_min_score": 0.30,
        "chat_max_per_doc": 3,
        "chat_search_mode": "hybrid",
        "chat_rerank": False,
        "chat_expand_neighbors": 0,
        "chat_rewrite_query": False,
        "chat_agentic": False,
        "chat_max_agent_steps": 4,
        "chat_doc_filter": [],
        "chat_agent_scope_kb": None,
        "chat_override_provider": "Default",
        "chat_override_model": "",
        "chat_max_tokens": 0,
        "_synced_chat_target": None,
        "_confirm_delete": None,
        "embedded_api_requested": False,
        "_custom_api_url_set": False,
        "_embedded_api_active": False,
        "api_key": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def sync_chat_settings_for_target(
    target_key: str,
    *,
    temperature: float = 0.7,
    use_kb: bool = True,
    limit: int = 10,
    min_score: float = 0.30,
    max_per_doc: int = 3,
) -> None:
    """Sync chat tuning defaults when the user switches to a different KB or Agent."""
    if st.session_state.get("_synced_chat_target") == target_key:
        return
    st.session_state._synced_chat_target = target_key
    st.session_state.chat_temperature = float(min(2.0, max(0.0, temperature)))
    st.session_state.chat_use_kb = bool(use_kb)
    st.session_state.chat_limit = int(min(100, max(1, limit)))
    st.session_state.chat_min_score = float(min(1.0, max(0.0, min_score)))
    st.session_state.chat_max_per_doc = int(min(50, max(1, max_per_doc)))
    st.session_state.chat_search_mode = "hybrid"
    st.session_state.chat_rerank = False
    st.session_state.chat_expand_neighbors = 0
    st.session_state.chat_rewrite_query = False
    st.session_state.chat_agentic = False
    st.session_state.chat_max_agent_steps = 4
    st.session_state.chat_doc_filter = []
    st.session_state.chat_agent_scope_kb = None


def load_conversation(base_url: str, conversation_id: str) -> bool:
    """Fetch a conversation from the backend and populate chat session state."""
    detail = api_request(base_url, "GET", f"/api/v1/conversations/{conversation_id}")
    if not detail:
        return False

    st.session_state.conversation_id = conversation_id
    msgs = detail.get("messages", [])
    loaded: List[Dict[str, Any]] = []
    for m in msgs:
        meta = m.get("metadata") or {}
        loaded.append(
            {
                "role": m["role"],
                "content": m["content"],
                "sources": meta.get("sources", []),
                "usage": meta.get("usage"),
                "provider": meta.get("provider"),
                "model": meta.get("model"),
                "created_at": m.get("created_at"),
            }
        )
    st.session_state.messages = loaded
    return True


def render_sources(
    sources: List[Dict[str, Any]],
    *,
    kb_name_by_id: Optional[Dict[str, str]] = None,
    expanded: bool = False,
) -> None:
    """Render grounded source citations as crisp, scannable cards."""
    if not sources:
        return
    label = f"Sources ({len(sources)})"
    with st.expander(label, expanded=expanded, **icon_kwargs(st.expander, ":material/attach_file:")):
        for idx, src in enumerate(sources, 1):
            filename = src.get("document_filename") or "Unknown document"
            chunk_idx = src.get("chunk_index")
            chunk_label = f"Chunk #{chunk_idx}" if chunk_idx is not None else "Chunk"
            page_num = src.get("page_number")
            section_path = src.get("section_path")
            score = src.get("similarity_score")
            score_pill = (
                pill_html(f"Score {score:.3f}", score_variant(score))
                if isinstance(score, (int, float))
                else pill_html("Score N/A", "slate")
            )
            kb_pill = ""
            src_kb_id = src.get("knowledge_base_id")
            if kb_name_by_id and src_kb_id and src_kb_id in kb_name_by_id:
                kb_pill = pill_html(kb_name_by_id[src_kb_id], "indigo")
            page_pill = pill_html(f"p. {page_num}", "slate") if page_num is not None else ""
            sec_pill = pill_html(str(section_path), "slate") if section_path else ""

            preview = (src.get("text_preview") or "").strip()
            preview_html = (
                f'<div class="di-citation-text">{escape_html(preview)}</div>'
                if preview
                else '<div class="di-citation-text"><em>No text preview available.</em></div>'
            )

            st.markdown(
                f"""
                <div class="di-citation">
                    <div class="di-citation-header">
                        <span class="di-citation-title">{idx}. {escape_html(filename)}</span>
                        <span>{kb_pill} {page_pill} {sec_pill} {pill_html(chunk_label, "slate")} {score_pill}</span>
                    </div>
                    {preview_html}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_usage_footer(
    usage: Optional[Dict[str, int]],
    *,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> None:
    """Render a compact metadata & token usage footer below an assistant response."""
    parts: List[str] = []
    if provider or model:
        model_label = f"{provider}/{model}" if provider and model else (model or provider)
        parts.append(pill_html(str(model_label), "slate"))

    if usage and any(usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
        prompt_t = usage.get("prompt_tokens", 0)
        comp_t = usage.get("completion_tokens", 0)
        total_t = usage.get("total_tokens", prompt_t + comp_t)
        parts.append(
            pill_html(f"Tokens: {total_t:,} ({prompt_t:,} in · {comp_t:,} out)", "slate")
        )

    if parts:
        st.markdown(
            f'<div class="di-usage-bar">{"".join(parts)}</div>',
            unsafe_allow_html=True,
        )


def _execute_delete(base_url: str, spec: Dict[str, Any]) -> bool:
    resource = spec["resource"]
    res_id = spec["id"]
    name = spec.get("name") or res_id

    if resource == "kb":
        res = api_request(base_url, "DELETE", f"/api/v1/knowledge-bases/{res_id}")
        if res is not None:
            if st.session_state.selected_kb_id == res_id:
                st.session_state.selected_kb_id = None
                reset_chat_state()
            if st.session_state.editing_kb_id == res_id:
                st.session_state.editing_kb_id = None
            if st.session_state.search_kb_id == res_id:
                st.session_state.search_results = None
                st.session_state.search_kb_id = None
            set_flash_toast(f"Deleted knowledge base '{name}'", icon=":material/delete:")
            return True

    elif resource == "agent":
        res = api_request(base_url, "DELETE", f"/api/v1/agents/{res_id}")
        if res is not None:
            if st.session_state.selected_agent_id == res_id:
                st.session_state.selected_agent_id = None
                reset_chat_state()
            if st.session_state.editing_agent_id == res_id:
                st.session_state.editing_agent_id = None
            set_flash_toast(f"Deleted agent '{name}'", icon=":material/delete:")
            return True

    elif resource == "document":
        kb_id = spec["kb_id"]
        res = api_request(
            base_url, "DELETE", f"/api/v1/knowledge-bases/{kb_id}/documents/{res_id}"
        )
        if res is not None:
            set_flash_toast(f"Deleted document '{name}'", icon=":material/delete:")
            return True

    elif resource == "conversation":
        res = api_request(base_url, "DELETE", f"/api/v1/conversations/{res_id}")
        if res is not None:
            if st.session_state.conversation_id == res_id:
                reset_chat_state()
            set_flash_toast("Deleted conversation", icon=":material/delete:")
            return True

    return False


def _render_delete_confirmation_body(base_url: str, spec: Dict[str, Any]) -> None:
    resource = spec["resource"]
    name = spec.get("name") or spec["id"]

    warning_map = {
        "kb": (
            f"Delete Knowledge Base **{name}**? This permanently deletes all uploaded "
            "documents, chunks, vector embeddings, and KB conversations."
        ),
        "agent": (
            f"Delete Agent **{name}**? Existing conversation records will be preserved "
            "without an agent reference."
        ),
        "document": (
            f"Delete document **{name}**? Its chunks and vector embeddings will be removed "
            "from the knowledge base."
        ),
        "conversation": f"Delete conversation **{name}** and all its messages?",
    }
    st.warning(warning_map.get(resource, f"Delete **{name}**?"))

    c1, c2 = st.columns(2)
    if c1.button(
        "Cancel",
        key=f"cancel_del_{resource}_{spec['id']}",
        **stretch_kwargs(st.button),
    ):
        st.session_state._confirm_delete = None
        st.rerun()
    if c2.button(
        "Yes, Delete",
        type="primary",
        key=f"confirm_del_{resource}_{spec['id']}",
        **stretch_kwargs(st.button),
    ):
        ok = _execute_delete(base_url, spec)
        st.session_state._confirm_delete = None
        if ok:
            st.rerun()


def request_delete_confirmation(
    base_url: str,
    resource: str,
    resource_id: str,
    name: str,
    *,
    kb_id: Optional[str] = None,
) -> None:
    """Open a safe delete confirmation dialog (or inline prompt on older Streamlit)."""
    spec = {
        "resource": resource,
        "id": resource_id,
        "name": name,
        "kb_id": kb_id,
    }
    if hasattr(st, "dialog"):
        @st.dialog("Confirm Deletion")
        def _modal() -> None:
            _render_delete_confirmation_body(base_url, spec)

        _modal()
    else:
        st.session_state._confirm_delete = spec


def render_pending_delete_dialog(base_url: str) -> None:
    """Render fallback inline confirmation when st.dialog is unavailable."""
    if hasattr(st, "dialog"):
        return
    spec = st.session_state.get("_confirm_delete")
    if not spec:
        return
    with st.container(border=True):
        _render_delete_confirmation_body(base_url, spec)


def render_conversation_sidebar(base_url: str, list_path: str) -> None:
    """Render clickable conversation history list with New Chat and safe Delete."""
    st.markdown('<div class="di-nav-label">Conversations</div>', unsafe_allow_html=True)

    if st.button(
        "New Chat",
        key="sidebar_new_chat_btn",
        **icon_kwargs(st.button, ":material/add_comment:"),
        **stretch_kwargs(st.button),
    ):
        reset_chat_state()
        st.rerun()

    convs = list_conversations(base_url, list_path, show_error=False)
    if not convs:
        st.caption("No previous conversations yet.")
        return

    limit = len(convs) if st.session_state.show_all_convs else 10
    visible = convs[:limit]
    del_icon = icon_kwargs(st.button, ":material/delete_outline:")
    del_label = "" if del_icon else "🗑"

    for conv in visible:
        cid = conv["conversation_id"]
        raw_title = (conv.get("title") or conv.get("preview") or "Untitled chat").strip()
        short_title = raw_title if len(raw_title) <= 16 else f"{raw_title[:15]}…"
        msg_count = conv.get("message_count", 0)
        ts = format_timestamp(conv.get("updated_at") or conv.get("created_at"))
        is_active = cid == st.session_state.conversation_id

        c1, c2 = centered_columns([5, 1])
        btn_type = "primary" if is_active else "secondary"
        if c1.button(
            f"{short_title} · {msg_count}",
            key=f"conv_pick_{cid}",
            type=btn_type,
            help=f"{raw_title}\nUpdated {ts} · {msg_count} message(s)",
            **stretch_kwargs(st.button),
        ):
            if not is_active and load_conversation(base_url, cid):
                st.rerun()

        if c2.button(
            del_label,
            key=f"conv_del_{cid}",
            help="Delete conversation",
            **del_icon,
            **stretch_kwargs(st.button),
        ):
            request_delete_confirmation(base_url, "conversation", cid, short_title)

    if len(convs) > 10:
        toggle_label = (
            "Show fewer"
            if st.session_state.show_all_convs
            else f"Show all ({len(convs)})"
        )
        if st.button(
            toggle_label,
            key="toggle_all_convs_btn",
            type="secondary",
            **stretch_kwargs(st.button),
        ):
            st.session_state.show_all_convs = not st.session_state.show_all_convs
            st.rerun()


def render_api_offline_view(
    base_url: str,
    error_detail: Optional[str],
    *,
    embedded_error: Optional[str] = None,
) -> None:
    """Display a clean onboarding & troubleshooting screen when API is unreachable."""
    render_empty_state(
        "Cannot connect to Document Intelligence API",
        f"No response from {base_url}. Start the built-in API server below, launch uvicorn manually, or update the Server URL in the sidebar.",
    )
    if embedded_error:
        st.error(f"Embedded API failed to start: {embedded_error}")
    elif error_detail:
        st.caption(f"Connection detail: `{error_detail}`")

    b1, b2, _ = st.columns([1.6, 1.3, 2.1])
    if b1.button(
        "Start Built-in API Server",
        type="primary",
        key="start_embedded_api_btn",
        **icon_kwargs(st.button, ":material/play_circle:"),
        **stretch_kwargs(st.button),
    ):
        st.session_state.embedded_api_requested = True
        st.session_state._custom_api_url_set = False
        st.rerun()

    if b2.button(
        "Retry Connection",
        key="retry_api_conn_btn",
        **icon_kwargs(st.button, ":material/refresh:"),
        **stretch_kwargs(st.button),
    ):
        st.rerun()

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("Start Local FastAPI Server")
            st.code(
                "uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload",
                language="bash",
            )
            st.caption(
                "Or set `DOC_INTEL_EMBEDDED_API=true` before running `streamlit run streamlit_app.py`."
            )
    with col2:
        with st.container(border=True):
            st.subheader("Or Start with Docker Compose")
            st.code("docker compose up --build", language="bash")
            st.caption("Verify health at `http://localhost:8000/health` once running.")
