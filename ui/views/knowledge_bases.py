"""Knowledge Base Studio view for creating, inspecting, editing, and deleting KBs."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import streamlit as st

from ui.api import DEFAULT_PROVIDER_MODELS, api_request
from ui.components import (
    icon_kwargs,
    request_delete_confirmation,
    reset_chat_state,
    set_flash_toast,
    stretch_kwargs,
)
from ui.styles import (
    escape_html,
    format_timestamp,
    parse_json_object,
    pill_html,
    render_banner,
    render_empty_state,
    render_metric_row,
)


def _render_edit_kb_panel(base_url: str, kb: Dict[str, Any]) -> None:
    with st.container(border=True):
        st.subheader(f"Edit Knowledge Base: {kb['name']}")
        st.caption(
            f"Embeddings remain fixed at `{kb.get('embedding_provider')}/{kb.get('embedding_model')}` "
            "to keep vector dimensions consistent."
        )

        with st.form(f"edit_kb_form_{kb['id']}"):
            name = st.text_input("Name", value=kb["name"])
            description = st.text_input(
                "Description", value=kb.get("description") or ""
            )
            system_prompt = st.text_area(
                "System Prompt (optional)",
                value=kb.get("system_prompt") or "",
                placeholder="Leave blank to use default Document Intelligence prompt",
                height=100,
            )

            providers = ["openai", "gemini", "anthropic"]
            cur_provider = kb.get("llm_provider") or "openai"
            c1, c2, c3 = st.columns(3)
            llm_provider = c1.selectbox(
                "LLM Provider",
                options=providers,
                index=providers.index(cur_provider) if cur_provider in providers else 0,
            )
            llm_model = c2.text_input(
                "LLM Model",
                value=kb.get("llm_model") or "",
                help="If switching provider without specifying a model, leave blank to use provider default.",
            )
            strategies = ["recursive", "llm"]
            cur_strat = kb.get("chunking_strategy") or "recursive"
            chunking_strategy = c3.selectbox(
                "Chunking Strategy",
                options=strategies,
                index=strategies.index(cur_strat) if cur_strat in strategies else 0,
            )

            cur_cs = int(kb.get("chunk_size", 2000))
            cur_co = int(kb.get("chunk_overlap", 200))
            cur_mc = int(kb.get("min_chunk_size", 200))
            k1, k2, k3 = st.columns(3)
            chunk_size = k1.number_input(
                "Chunk Size",
                min_value=min(100, max(1, cur_cs)),
                max_value=max(20000, cur_cs),
                value=max(1, cur_cs),
                step=100,
            )
            chunk_overlap = k2.number_input(
                "Chunk Overlap",
                min_value=0,
                max_value=max(10000, cur_co),
                value=max(0, cur_co),
                step=50,
            )
            min_chunk_size = k3.number_input(
                "Min Chunk Size",
                min_value=0,
                max_value=max(10000, cur_mc),
                value=max(0, cur_mc),
                step=50,
            )

            existing_meta = kb.get("metadata") or {}
            meta_text = st.text_area(
                "Metadata (JSON object)",
                value=json.dumps(existing_meta, indent=2) if existing_meta else "",
                height=80,
            )

            b1, b2 = st.columns(2)
            save = b1.form_submit_button(
                "Save Changes",
                type="primary",
                **icon_kwargs(st.form_submit_button, ":material/save:"),
                **stretch_kwargs(st.form_submit_button),
            )
            cancel = b2.form_submit_button(
                "Cancel",
                **stretch_kwargs(st.form_submit_button),
            )

        if cancel:
            st.session_state.editing_kb_id = None
            st.rerun()

        if save:
            if not name.strip():
                st.warning("Knowledge Base name is required.")
                return
            if int(chunk_overlap) >= int(chunk_size):
                st.warning("Chunk Overlap must be strictly less than Chunk Size.")
                return
            parsed_meta, err = parse_json_object(meta_text)
            if err:
                st.error(f"Metadata JSON error: {err}")
                return

            eff_model: Any = llm_model.strip() or None
            if llm_provider != cur_provider and eff_model == (kb.get("llm_model") or ""):
                eff_model = None

            payload: Dict[str, Any] = {
                "name": name.strip(),
                "description": description.strip(),
                "system_prompt": system_prompt.strip(),
                "llm_provider": llm_provider,
                "llm_model": eff_model,
                "chunking_strategy": chunking_strategy,
                "chunk_size": int(chunk_size),
                "chunk_overlap": int(chunk_overlap),
                "min_chunk_size": int(min_chunk_size),
                "metadata": parsed_meta if parsed_meta is not None else {},
            }
            updated = api_request(
                base_url,
                "PATCH",
                f"/api/v1/knowledge-bases/{kb['id']}",
                json=payload,
            )
            if updated:
                st.session_state.editing_kb_id = None
                set_flash_toast(
                    f"Updated knowledge base '{updated['name']}'",
                    icon=":material/check_circle:",
                )
                st.rerun()


def _render_create_kb_form(base_url: str) -> None:
    st.caption(
        "Default models — OpenAI: `gpt-4o-mini` / `text-embedding-3-small` · "
        "Gemini: `gemini-3.5-flash-lite` / `gemini-embedding-001` · "
        "Anthropic: `claude-sonnet-4-20250514`"
    )
    nonce = st.session_state.get("_create_kb_nonce", 0)
    with st.form(f"create_kb_studio_form_{nonce}", clear_on_submit=False):
        name = st.text_input("Name *", placeholder="e.g. Product Contracts")
        description = st.text_input(
            "Description",
            placeholder="Brief description of what documents live in this knowledge base",
        )
        system_prompt = st.text_area(
            "Custom System Prompt (optional)",
            placeholder="Leave blank to use the built-in Document Intelligence grounding prompt",
            height=100,
        )

        c1, c2 = st.columns(2)
        llm_provider = c1.selectbox(
            "LLM Provider", options=["openai", "gemini", "anthropic"], index=0
        )
        llm_model = c2.text_input(
            "LLM Model (optional)",
            placeholder=f"e.g. {DEFAULT_PROVIDER_MODELS['openai']['llm']} or {DEFAULT_PROVIDER_MODELS['gemini']['llm']}",
        )

        c3, c4 = st.columns(2)
        emb_provider = c3.selectbox(
            "Embedding Provider", options=["openai", "gemini"], index=0
        )
        emb_model = c4.text_input(
            "Embedding Model (optional)",
            placeholder=f"e.g. {DEFAULT_PROVIDER_MODELS['openai']['embedding']} or {DEFAULT_PROVIDER_MODELS['gemini']['embedding']}",
        )

        with st.expander("Advanced Chunking & Metadata", expanded=False):
            a1, a2, a3, a4 = st.columns(4)
            chunking_strategy = a1.selectbox(
                "Chunking", options=["recursive", "llm"], index=0
            )
            chunk_size = a2.number_input(
                "Chunk Size", min_value=100, max_value=20000, value=2000, step=100
            )
            chunk_overlap = a3.number_input(
                "Chunk Overlap", min_value=0, max_value=10000, value=200, step=50
            )
            min_chunk_size = a4.number_input(
                "Min Chunk Size", min_value=0, max_value=10000, value=200, step=50
            )
            meta_text = st.text_input(
                "Metadata JSON (optional)",
                placeholder='{"department": "legal"}',
            )

        submitted = st.form_submit_button(
            "Create Knowledge Base",
            type="primary",
            **icon_kwargs(st.form_submit_button, ":material/add_circle:"),
        )

    if not submitted:
        return

    if not name.strip():
        st.warning("Knowledge Base name is required.")
        return
    if int(chunk_overlap) >= int(chunk_size):
        st.warning("Chunk Overlap must be strictly less than Chunk Size.")
        return
    parsed_meta, err = parse_json_object(meta_text)
    if err:
        st.error(f"Metadata JSON error: {err}")
        return

    created = api_request(
        base_url,
        "POST",
        "/api/v1/knowledge-bases",
        json={
            "name": name.strip(),
            "description": description.strip() or None,
            "system_prompt": system_prompt.strip() or None,
            "llm_provider": llm_provider,
            "llm_model": llm_model.strip() or None,
            "embedding_provider": emb_provider,
            "embedding_model": emb_model.strip() or None,
            "chunking_strategy": chunking_strategy,
            "chunk_size": int(chunk_size),
            "chunk_overlap": int(chunk_overlap),
            "min_chunk_size": int(min_chunk_size),
            "metadata": parsed_meta,
        },
    )
    if created:
        st.session_state._create_kb_nonce = nonce + 1
        st.session_state.selected_kb_id = created["id"]
        st.session_state.chat_mode = "Knowledge Base"
        reset_chat_state()
        set_flash_toast(
            f"Created knowledge base '{created['name']}'",
            icon=":material/check_circle:",
        )
        st.rerun()


def render_knowledge_bases_view(
    base_url: str,
    *,
    knowledge_bases: List[Dict[str, Any]],
    agents: List[Dict[str, Any]],
) -> None:
    """Render Knowledge Base management studio."""
    render_banner(
        "Knowledge Base Studio",
        subtitle="Create and manage isolated knowledge namespaces with dedicated embeddings, chunking rules, and system prompts.",
    )

    total_docs = sum(int(kb.get("document_count") or 0) for kb in knowledge_bases)
    render_metric_row(
        [
            ("Knowledge Bases", len(knowledge_bases)),
            ("Total Documents", total_docs),
            ("Configured Agents", len(agents)),
        ]
    )
    st.write("")

    tab_list, tab_create = st.tabs(["All Knowledge Bases", "Create Knowledge Base"])

    with tab_list:
        editing_id = st.session_state.get("editing_kb_id")
        if editing_id:
            target = next((k for k in knowledge_bases if k["id"] == editing_id), None)
            if target:
                _render_edit_kb_panel(base_url, target)
            else:
                st.session_state.editing_kb_id = None

        if not knowledge_bases:
            render_empty_state(
                "No Knowledge Bases Created Yet",
                "Switch to the 'Create Knowledge Base' tab above to set up your first isolated document namespace.",
            )
        else:
            cols = st.columns(2)
            for idx, kb in enumerate(knowledge_bases):
                kid = kb["id"]
                is_active = kid == st.session_state.selected_kb_id
                with cols[idx % 2]:
                    with st.container(border=True):
                        doc_cnt = kb.get("document_count", 0)
                        pills = [
                            pill_html(f"{doc_cnt} docs", "emerald" if doc_cnt else "amber"),
                            pill_html(
                                f"LLM: {kb.get('llm_provider', 'openai')}/{kb.get('llm_model', '')}",
                                "indigo" if is_active else "slate",
                            ),
                            pill_html(
                                f"Embed: {kb.get('embedding_provider', 'openai')}/{kb.get('embedding_model', '')}",
                                "slate",
                            ),
                            pill_html(
                                f"{kb.get('chunking_strategy', 'recursive')} ({kb.get('chunk_size', 2000)}/{kb.get('chunk_overlap', 200)})",
                                "slate",
                            ),
                        ]
                        desc = kb.get("description") or "No description provided."
                        st.markdown(
                            f'<div class="di-card-title">{escape_html(kb["name"])}</div>'
                            f'<div class="di-card-sub">{escape_html(desc)}</div>'
                            f'<div class="di-pills">{"".join(pills)}</div>',
                            unsafe_allow_html=True,
                        )
                        st.caption(
                            f"ID: `{kid[:8]}…` · Updated {format_timestamp(kb.get('updated_at'))}"
                        )

                        a1, a2, a3, a4 = st.columns(4)
                        if a1.button(
                            "Chat",
                            key=f"kb_card_chat_{kid}",
                            type="primary" if is_active else "secondary",
                            **icon_kwargs(st.button, ":material/chat:"),
                            **stretch_kwargs(st.button),
                        ):
                            st.session_state.selected_kb_id = kid
                            st.session_state.chat_mode = "Knowledge Base"
                            st.session_state.active_view = "Chat"
                            reset_chat_state()
                            st.rerun()
                        if a2.button(
                            "Docs",
                            key=f"kb_card_docs_{kid}",
                            **icon_kwargs(st.button, ":material/description:"),
                            **stretch_kwargs(st.button),
                        ):
                            st.session_state.selected_kb_id = kid
                            st.session_state.active_view = "Documents"
                            st.rerun()
                        if a3.button(
                            "Edit",
                            key=f"kb_card_edit_{kid}",
                            **icon_kwargs(st.button, ":material/edit:"),
                            **stretch_kwargs(st.button),
                        ):
                            st.session_state.editing_kb_id = kid
                            st.rerun()
                        if a4.button(
                            "Delete",
                            key=f"kb_card_del_{kid}",
                            **icon_kwargs(st.button, ":material/delete_outline:"),
                            **stretch_kwargs(st.button),
                        ):
                            request_delete_confirmation(base_url, "kb", kid, kb["name"])

    with tab_create:
        with st.container(border=True):
            st.subheader("New Knowledge Base")
            _render_create_kb_form(base_url)
