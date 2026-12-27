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
from ui.components import render_api_offline_view, render_pending_delete_dialog
from ui.embedded import (
    ensure_embedded_api,
    should_auto_start_embedded_api,
    sync_secrets_to_env,
)
from ui.sidebar import render_sidebar
from ui.state import (
    ensure_session_defaults,
    flush_flash_toast,
    resolve_active_selections,
)
from ui.styles import inject_styles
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
    active_kb, active_agent = resolve_active_selections(knowledge_bases, agents)

render_sidebar(
    base_url,
    health_ok=health_ok,
    health_data=health_data,
    knowledge_bases=knowledge_bases,
    agents=agents,
    active_kb=active_kb,
    active_agent=active_agent,
)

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
