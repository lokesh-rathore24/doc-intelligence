"""Streamlit session state initialization, target synchronization, and notifications."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

from ui.api import api_request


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


def resolve_active_selections(
    knowledge_bases: List[Dict[str, Any]],
    agents: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Reconcile selected_kb_id / selected_agent_id against fetched records."""
    active_kb: Optional[Dict[str, Any]] = None
    active_agent: Optional[Dict[str, Any]] = None

    if knowledge_bases:
        kb_ids = [kb["id"] for kb in knowledge_bases]
        if st.session_state.selected_kb_id not in kb_ids:
            st.session_state.selected_kb_id = kb_ids[0]
        active_kb = next(
            (kb for kb in knowledge_bases if kb["id"] == st.session_state.selected_kb_id),
            None,
        )
    else:
        st.session_state.selected_kb_id = None

    if agents:
        ag_ids = [a["id"] for a in agents]
        if st.session_state.selected_agent_id not in ag_ids:
            st.session_state.selected_agent_id = ag_ids[0]
        active_agent = next(
            (a for a in agents if a["id"] == st.session_state.selected_agent_id),
            None,
        )
    else:
        st.session_state.selected_agent_id = None

    return active_kb, active_agent
