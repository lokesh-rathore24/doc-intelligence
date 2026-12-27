"""Sidebar rendering helpers for Document Intelligence Studio."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from ui.components import (
    WORKSPACE_NAV,
    icon_kwargs,
    render_conversation_sidebar,
    reset_chat_state,
    stretch_kwargs,
)
from ui.styles import escape_html


def _render_brand_and_status(
    base_url: str, health_ok: bool, health_data: Dict[str, Any]
) -> None:
    st.markdown(
        """
        <div class="di-brand">
            <div class="di-brand-icon">DI</div>
            <div>
                <p class="di-brand-title">Document Intelligence</p>
                <p class="di-brand-sub">RAG &amp; Agent Studio</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    version_str = f"v{health_data['version']}" if health_data.get("version") else ""
    dot_cls = "di-dot-ok" if health_ok else "di-dot-err"
    status_label = f"Connected {version_str}".strip() if health_ok else "API Offline"
    host_short = (
        "Open Embedded"
        if health_ok and st.session_state.get("_embedded_api_active")
        else base_url.replace("http://", "").replace("https://", "")
    )
    st.markdown(
        f"""
        <div class="di-status-row">
            <span class="di-status-label"><span class="di-dot {dot_cls}"></span>{escape_html(status_label)}</span>
            <span class="di-status-host" title="{escape_html(base_url)}">{escape_html(host_short)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_connection_popover(base_url: str, health_ok: bool) -> None:
    server_box = (
        st.popover(
            "Server Connection",
            **icon_kwargs(st.popover, ":material/dns:"),
            **stretch_kwargs(st.popover),
        )
        if hasattr(st, "popover")
        else st.expander("Server Connection", expanded=not health_ok)
    )
    with server_box:
        if st.session_state.get("_embedded_api_active"):
            st.caption("Built-in FastAPI server is running in this process.")
        new_url = st.text_input("API Base URL", value=base_url)
        new_api_key = st.text_input(
            "API Key (optional)",
            value=st.session_state.get("api_key", ""),
            type="password",
        )
        if st.button(
            "Apply & Check",
            key="apply_api_url_btn",
            type="primary",
            **stretch_kwargs(st.button),
        ):
            cleaned = new_url.strip() or "http://localhost:8000"
            st.session_state.api_key = new_api_key.strip()
            st.session_state._custom_api_url_set = True
            if cleaned != st.session_state.api_base_url:
                st.session_state.api_base_url = cleaned
                st.session_state._embedded_api_active = False
                st.session_state.selected_kb_id = None
                st.session_state.selected_agent_id = None
                reset_chat_state()
            st.rerun()


def _render_workspace_nav() -> None:
    st.markdown('<div class="di-nav-label">Workspace</div>', unsafe_allow_html=True)
    for view_name, icon_name, view_help in WORKSPACE_NAV:
        is_current = st.session_state.active_view == view_name
        if st.button(
            view_name,
            key=f"nav_btn_{view_name}",
            type="primary" if is_current else "secondary",
            help=view_help,
            **icon_kwargs(st.button, icon_name),
            **stretch_kwargs(st.button),
        ):
            if not is_current:
                st.session_state.active_view = view_name
                st.rerun()


def _render_kb_selector(
    knowledge_bases: List[Dict[str, Any]],
    *,
    label: str = "Knowledge Base",
    label_visibility: str = "collapsed",
) -> None:
    kb_ids = [kb["id"] for kb in knowledge_bases]
    kb_labels = {
        kb["id"]: f"{kb['name']} ({kb.get('document_count', 0)} docs)"
        for kb in knowledge_bases
    }
    chosen_kb = st.selectbox(
        label,
        options=kb_ids,
        index=kb_ids.index(st.session_state.selected_kb_id),
        format_func=lambda k: kb_labels.get(k, k),
        label_visibility=label_visibility,
    )
    if chosen_kb != st.session_state.selected_kb_id:
        st.session_state.selected_kb_id = chosen_kb
        reset_chat_state()
        st.rerun()


def _render_chat_target_controls(
    base_url: str,
    *,
    knowledge_bases: List[Dict[str, Any]],
    agents: List[Dict[str, Any]],
    active_kb: Optional[Dict[str, Any]],
    active_agent: Optional[Dict[str, Any]],
) -> None:
    st.markdown('<div class="di-nav-label">Chat Target</div>', unsafe_allow_html=True)
    mode = st.radio(
        "Chat Target Mode",
        options=["Knowledge Base", "Agent"],
        index=0 if st.session_state.chat_mode == "Knowledge Base" else 1,
        horizontal=True,
        label_visibility="collapsed",
    )
    if mode != st.session_state.chat_mode:
        st.session_state.chat_mode = mode
        reset_chat_state()
        st.rerun()

    if mode == "Knowledge Base":
        if knowledge_bases:
            _render_kb_selector(
                knowledge_bases,
                label="Active Knowledge Base",
                label_visibility="visible",
            )
            if active_kb:
                render_conversation_sidebar(
                    base_url,
                    f"/api/v1/knowledge-bases/{active_kb['id']}/conversations",
                )
        else:
            st.info("No Knowledge Bases yet. Create one in Knowledge Bases.")
        return

    if agents:
        ag_ids = [a["id"] for a in agents]
        ag_labels = {
            a["id"]: f"{a['name']} ({len(a.get('knowledge_base_ids', []))} KB)"
            for a in agents
        }
        chosen_ag = st.selectbox(
            "Active Agent",
            options=ag_ids,
            index=ag_ids.index(st.session_state.selected_agent_id),
            format_func=lambda aid: ag_labels.get(aid, aid),
        )
        if chosen_ag != st.session_state.selected_agent_id:
            st.session_state.selected_agent_id = chosen_ag
            reset_chat_state()
            st.rerun()
        if active_agent:
            render_conversation_sidebar(
                base_url,
                f"/api/v1/agents/{active_agent['id']}/conversations",
            )
    else:
        st.info("No Agents yet. Create one in Agents.")


def render_sidebar(
    base_url: str,
    *,
    health_ok: bool,
    health_data: Dict[str, Any],
    knowledge_bases: List[Dict[str, Any]],
    agents: List[Dict[str, Any]],
    active_kb: Optional[Dict[str, Any]],
    active_agent: Optional[Dict[str, Any]],
) -> None:
    """Render sidebar brand, API status, workspace navigation, target pickers, and chats."""
    with st.sidebar:
        _render_brand_and_status(base_url, health_ok, health_data)
        _render_connection_popover(base_url, health_ok)
        _render_workspace_nav()

        if not health_ok:
            return

        current_view = st.session_state.active_view
        if current_view == "Chat":
            _render_chat_target_controls(
                base_url,
                knowledge_bases=knowledge_bases,
                agents=agents,
                active_kb=active_kb,
                active_agent=active_agent,
            )
        elif current_view in ("Documents", "Search") and knowledge_bases:
            st.markdown(
                '<div class="di-nav-label">Target Knowledge Base</div>',
                unsafe_allow_html=True,
            )
            _render_kb_selector(knowledge_bases)
