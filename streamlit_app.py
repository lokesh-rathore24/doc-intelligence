"""
Document Intelligence Studio — Streamlit UI

Run with:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import streamlit as st

from doc_intelligence import configure_logging
from ui.api import check_health, list_agents, list_documents, list_knowledge_bases
from ui.components import (
    WORKSPACE_NAV,
    ensure_session_defaults,
    flush_flash_toast,
    icon_kwargs,
    render_api_offline_view,
    render_conversation_sidebar,
    render_pending_delete_dialog,
    reset_chat_state,
    stretch_kwargs,
)
from ui.embedded import (
    ensure_embedded_api,
    should_auto_start_embedded_api,
    sync_secrets_to_env,
)
from ui.styles import escape_html, inject_styles
from ui.views.agents import render_agents_view
from ui.views.chat import render_chat_view
from ui.views.documents import render_documents_view
from ui.views.knowledge_bases import render_knowledge_bases_view
from ui.views.search import render_search_view

configure_logging(configure_root=True)

st.set_page_config(
    page_title="Document Intelligence Studio",
    page_icon=":material/auto_stories:",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_styles()
sync_secrets_to_env()
ensure_session_defaults(os.getenv("DOC_INTEL_API_URL", "http://localhost:8000"))
flush_flash_toast()

embedded_api_error: Optional[str] = None
want_embedded = (
    should_auto_start_embedded_api()
    and not st.session_state.get("_custom_api_url_set")
) or bool(st.session_state.get("embedded_api_requested"))

if want_embedded:
    emb_url, emb_err = ensure_embedded_api()
    if emb_url:
        st.session_state.api_base_url = emb_url
        st.session_state._embedded_api_active = True
        st.session_state.embedded_api_requested = False
    else:
        embedded_api_error = emb_err
        st.session_state.embedded_api_requested = False

base_url: str = st.session_state.api_base_url
health_ok, health_data, health_err = check_health(base_url)

knowledge_bases: List[Dict[str, Any]] = []
agents: List[Dict[str, Any]] = []
kb_name_by_id: Dict[str, str] = {}
active_kb: Optional[Dict[str, Any]] = None
active_agent: Optional[Dict[str, Any]] = None
docs_in_kb: List[Dict[str, Any]] = []

if health_ok:
    knowledge_bases = list_knowledge_bases(base_url, show_error=True)
    agents = list_agents(base_url, show_error=True)
    kb_name_by_id = {kb["id"]: kb["name"] for kb in knowledge_bases}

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

# ------------------------------------------------------------------
# Sidebar: Brand, Connection, Navigation, Target & Conversations
# ------------------------------------------------------------------
with st.sidebar:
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

    if health_ok:
        current_view = st.session_state.active_view

        if current_view == "Chat":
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
                    kb_ids = [kb["id"] for kb in knowledge_bases]
                    kb_labels = {
                        kb["id"]: f"{kb['name']} ({kb.get('document_count', 0)} docs)"
                        for kb in knowledge_bases
                    }
                    chosen_kb = st.selectbox(
                        "Active Knowledge Base",
                        options=kb_ids,
                        index=kb_ids.index(st.session_state.selected_kb_id),
                        format_func=lambda k: kb_labels.get(k, k),
                    )
                    if chosen_kb != st.session_state.selected_kb_id:
                        st.session_state.selected_kb_id = chosen_kb
                        reset_chat_state()
                        st.rerun()
                    if active_kb:
                        render_conversation_sidebar(
                            base_url,
                            f"/api/v1/knowledge-bases/{active_kb['id']}/conversations",
                        )
                else:
                    st.info("No Knowledge Bases yet. Create one in Knowledge Bases.")
            else:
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

        elif current_view in ("Documents", "Search") and knowledge_bases:
            st.markdown(
                '<div class="di-nav-label">Target Knowledge Base</div>',
                unsafe_allow_html=True,
            )
            kb_ids = [kb["id"] for kb in knowledge_bases]
            kb_labels = {
                kb["id"]: f"{kb['name']} ({kb.get('document_count', 0)} docs)"
                for kb in knowledge_bases
            }
            chosen_kb = st.selectbox(
                "Knowledge Base",
                options=kb_ids,
                index=kb_ids.index(st.session_state.selected_kb_id),
                format_func=lambda k: kb_labels.get(k, k),
                label_visibility="collapsed",
            )
            if chosen_kb != st.session_state.selected_kb_id:
                st.session_state.selected_kb_id = chosen_kb
                reset_chat_state()
                st.rerun()

# ------------------------------------------------------------------
# Main Workspace Routing
# ------------------------------------------------------------------
if not health_ok:
    render_api_offline_view(
        base_url,
        health_err,
        embedded_error=embedded_api_error,
    )
    st.stop()

current_view = st.session_state.active_view
if active_kb and current_view in ("Chat", "Documents", "Search"):
    docs_in_kb = list_documents(base_url, active_kb["id"], show_error=True)

if current_view == "Chat":
    render_chat_view(
        base_url,
        knowledge_bases=knowledge_bases,
        agents=agents,
        kb_name_by_id=kb_name_by_id,
        active_kb=active_kb,
        active_agent=active_agent,
        docs_in_kb=docs_in_kb,
    )
elif current_view == "Documents":
    render_documents_view(
        base_url,
        knowledge_bases=knowledge_bases,
        active_kb=active_kb,
        docs_in_kb=docs_in_kb,
    )
elif current_view == "Search":
    render_search_view(
        base_url,
        knowledge_bases=knowledge_bases,
        active_kb=active_kb,
        docs_in_kb=docs_in_kb,
    )
elif current_view == "Knowledge Bases":
    render_knowledge_bases_view(
        base_url,
        knowledge_bases=knowledge_bases,
        agents=agents,
    )
elif current_view == "Agents":
    render_agents_view(
        base_url,
        knowledge_bases=knowledge_bases,
        agents=agents,
        kb_name_by_id=kb_name_by_id,
    )

render_pending_delete_dialog(base_url)
