"""AI Agent Studio view for creating, editing, binding KBs, and managing Agents."""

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


def _render_edit_agent_panel(
    base_url: str,
    agent: Dict[str, Any],
    knowledge_bases: List[Dict[str, Any]],
    kb_name_by_id: Dict[str, str],
) -> None:
    with st.container(border=True):
        st.subheader(f"Edit Agent: {agent['name']}")

        with st.form(f"edit_agent_form_{agent['id']}"):
            name = st.text_input("Agent Name *", value=agent["name"])
            description = st.text_input(
                "Description", value=agent.get("description") or ""
            )
            system_prompt = st.text_area(
                "System Prompt *",
                value=agent["system_prompt"],
                height=130,
            )
            attached_kbs = st.multiselect(
                "Attached Knowledge Base(s)",
                options=[kb["id"] for kb in knowledge_bases],
                default=[
                    k for k in agent.get("knowledge_base_ids", []) if k in kb_name_by_id
                ],
                format_func=lambda k: kb_name_by_id.get(k, k),
            )

            provider_opts = ["inherit", "openai", "gemini", "anthropic"]
            cur_provider = agent.get("llm_provider") or "inherit"
            c1, c2, c3, c4 = st.columns(4)
            llm_provider = c1.selectbox(
                "LLM Provider",
                options=provider_opts,
                index=(
                    provider_opts.index(cur_provider)
                    if cur_provider in provider_opts
                    else 0
                ),
            )
            llm_model = c2.text_input(
                "LLM Model (optional)",
                value=agent.get("llm_model") or "",
            )
            temperature = c3.slider(
                "Temperature",
                0.0,
                2.0,
                float(agent.get("temperature", 0.7)),
                0.05,
            )
            cur_mt = int(agent.get("max_tokens") or 0)
            max_tokens = c4.number_input(
                "Max Tokens (0 = default)",
                min_value=0,
                max_value=max(32768, cur_mt),
                value=max(0, cur_mt),
                step=128,
            )

            with st.expander("Retrieval & Filter Tuning", expanded=False):
                r1, r2, r3, r4 = st.columns(4)
                use_kb = r1.checkbox(
                    "Use Knowledge Base (RAG)",
                    value=bool(agent.get("use_knowledge_base", True)),
                )
                cur_rl = int(agent.get("retrieval_limit", 10))
                retrieval_limit = r2.number_input(
                    "Retrieval Limit",
                    min_value=min(1, cur_rl),
                    max_value=max(100, cur_rl),
                    value=max(1, cur_rl),
                )
                min_score = r3.slider(
                    "Min Score",
                    0.0,
                    1.0,
                    float(min(1.0, max(0.0, agent.get("min_similarity_score", 0.3)))),
                    0.05,
                )
                cur_mpd = int(agent.get("max_per_document") or 3)
                max_per_doc = r4.number_input(
                    "Max / Doc",
                    min_value=min(1, cur_mpd),
                    max_value=max(50, cur_mpd),
                    value=max(1, cur_mpd),
                )
                existing_filters = agent.get("default_filters") or {}
                default_filters_raw = st.text_area(
                    "Default Filters JSON (optional)",
                    value=(
                        json.dumps(existing_filters, indent=2)
                        if existing_filters
                        else ""
                    ),
                    height=80,
                )

            b1, b2 = st.columns(2)
            save = b1.form_submit_button(
                "Save Agent Changes",
                type="primary",
                **icon_kwargs(st.form_submit_button, ":material/save:"),
                **stretch_kwargs(st.form_submit_button),
            )
            cancel = b2.form_submit_button(
                "Cancel",
                **stretch_kwargs(st.form_submit_button),
            )

        if cancel:
            st.session_state.editing_agent_id = None
            st.rerun()

        if save:
            if not name.strip() or not system_prompt.strip():
                st.warning("Agent name and system prompt are required.")
                return
            parsed_filters, err = parse_json_object(default_filters_raw)
            if err:
                st.error(f"Default Filters JSON error: {err}")
                return

            eff_provider = None if llm_provider == "inherit" else llm_provider
            eff_model: Any = llm_model.strip() or None
            if (
                eff_provider is not None
                and eff_provider != agent.get("llm_provider")
                and eff_model == (agent.get("llm_model") or "")
            ):
                eff_model = None

            payload: Dict[str, Any] = {
                "name": name.strip(),
                "description": description.strip(),
                "system_prompt": system_prompt.strip(),
                "knowledge_base_ids": attached_kbs,
                "llm_provider": eff_provider,
                "llm_model": eff_model,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens) if int(max_tokens) > 0 else None,
                "use_knowledge_base": bool(use_kb),
                "retrieval_limit": int(retrieval_limit),
                "min_similarity_score": float(min_score),
                "max_per_document": int(max_per_doc),
                "default_filters": parsed_filters if parsed_filters is not None else {},
            }
            updated = api_request(
                base_url,
                "PATCH",
                f"/api/v1/agents/{agent['id']}",
                json=payload,
            )
            if updated:
                st.session_state.editing_agent_id = None
                set_flash_toast(
                    f"Updated agent '{updated['name']}'",
                    icon=":material/check_circle:",
                )
                st.rerun()


def _render_create_agent_form(
    base_url: str,
    knowledge_bases: List[Dict[str, Any]],
    kb_name_by_id: Dict[str, str],
) -> None:
    nonce = st.session_state.get("_create_agent_nonce", 0)
    with st.form(f"create_agent_studio_form_{nonce}", clear_on_submit=False):
        name = st.text_input("Agent Name *", placeholder="e.g. Legal & SLA Reviewer")
        description = st.text_input(
            "Description",
            placeholder="Optional summary of the agent's role and expertise",
        )
        system_prompt = st.text_area(
            "System Prompt *",
            placeholder=(
                "You are an expert technical & policy analyst. Answer accurately based on "
                "the attached knowledge bases and cite exact document filenames."
            ),
            height=130,
        )
        attached_kbs = st.multiselect(
            "Attach Knowledge Base(s)",
            options=[kb["id"] for kb in knowledge_bases],
            format_func=lambda k: kb_name_by_id.get(k, k),
        )

        c1, c2, c3, c4 = st.columns(4)
        llm_provider = c1.selectbox(
            "LLM Provider", options=["inherit", "openai", "gemini", "anthropic"], index=0
        )
        llm_model = c2.text_input(
            "LLM Model (optional)",
            placeholder=f"{DEFAULT_PROVIDER_MODELS['openai']['llm']} / {DEFAULT_PROVIDER_MODELS['gemini']['llm']}",
        )
        temperature = c3.slider("Temperature", 0.0, 2.0, 0.7, 0.05)
        max_tokens = c4.number_input(
            "Max Tokens (0 = default)", min_value=0, max_value=32768, value=0, step=128
        )

        with st.expander("Retrieval & Filter Tuning", expanded=False):
            r1, r2, r3, r4 = st.columns(4)
            use_kb = r1.checkbox("Use Knowledge Base (RAG)", value=True)
            retrieval_limit = r2.number_input(
                "Retrieval Limit", min_value=1, max_value=100, value=10
            )
            min_score = r3.slider("Min Score", 0.0, 1.0, 0.30, 0.05)
            max_per_doc = r4.number_input(
                "Max / Doc", min_value=1, max_value=50, value=3
            )
            default_filters_raw = st.text_input(
                "Default Filters JSON (optional)",
                placeholder='e.g. {"file_type": "pdf"}',
            )

        submitted = st.form_submit_button(
            "Create Agent",
            type="primary",
            **icon_kwargs(st.form_submit_button, ":material/add_circle:"),
        )

    if not submitted:
        return

    if not name.strip() or not system_prompt.strip():
        st.warning("Agent name and system prompt are required.")
        return

    parsed_filters, err = parse_json_object(default_filters_raw)
    if err:
        st.error(f"Default Filters JSON error: {err}")
        return

    created = api_request(
        base_url,
        "POST",
        "/api/v1/agents",
        json={
            "name": name.strip(),
            "description": description.strip() or None,
            "system_prompt": system_prompt.strip(),
            "knowledge_base_ids": attached_kbs,
            "llm_provider": None if llm_provider == "inherit" else llm_provider,
            "llm_model": llm_model.strip() or None,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens) if int(max_tokens) > 0 else None,
            "use_knowledge_base": bool(use_kb),
            "retrieval_limit": int(retrieval_limit),
            "min_similarity_score": float(min_score),
            "max_per_document": int(max_per_doc),
            "default_filters": parsed_filters,
        },
    )
    if created:
        st.session_state._create_agent_nonce = nonce + 1
        st.session_state.selected_agent_id = created["id"]
        st.session_state.chat_mode = "Agent"
        reset_chat_state()
        set_flash_toast(
            f"Created agent '{created['name']}'",
            icon=":material/check_circle:",
        )
        st.rerun()


def render_agents_view(
    base_url: str,
    *,
    knowledge_bases: List[Dict[str, Any]],
    agents: List[Dict[str, Any]],
    kb_name_by_id: Dict[str, str],
) -> None:
    """Render the AI Agent Studio view."""
    render_banner(
        "AI Agent Studio",
        subtitle="Configure specialized personas with dedicated system prompts, retrieval rules, and single- or multi-KB bindings.",
    )

    multi_kb_count = sum(
        1 for a in agents if len(a.get("knowledge_base_ids", [])) > 1
    )
    rag_enabled_count = sum(1 for a in agents if a.get("use_knowledge_base", True))
    render_metric_row(
        [
            ("Configured Agents", len(agents)),
            ("RAG Enabled", rag_enabled_count),
            ("Multi-KB Agents", multi_kb_count),
            ("Available KBs", len(knowledge_bases)),
        ]
    )
    st.write("")

    tab_list, tab_create = st.tabs(["All Agents", "Create New Agent"])

    with tab_list:
        editing_id = st.session_state.get("editing_agent_id")
        if editing_id:
            target = next((a for a in agents if a["id"] == editing_id), None)
            if target:
                _render_edit_agent_panel(
                    base_url, target, knowledge_bases, kb_name_by_id
                )
            else:
                st.session_state.editing_agent_id = None

        if not agents:
            render_empty_state(
                "No Agents Configured Yet",
                "Create an Agent in the next tab to pair a custom persona and system prompt with one or more Knowledge Bases.",
            )
        else:
            cols = st.columns(2)
            for idx, agent in enumerate(agents):
                aid = agent["id"]
                is_active = aid == st.session_state.selected_agent_id
                attached = agent.get("knowledge_base_ids", [])

                with cols[idx % 2]:
                    with st.container(border=True):
                        pills = []
                        if attached:
                            for kid in attached:
                                pills.append(
                                    pill_html(kb_name_by_id.get(kid, kid[:8]), "indigo")
                                )
                        else:
                            pills.append(pill_html("No KBs attached", "amber"))

                        llm_str = (
                            f"{agent.get('llm_provider') or 'inherit'}/"
                            f"{agent.get('llm_model') or 'default'}"
                        )
                        pills.append(pill_html(f"LLM: {llm_str}", "slate"))
                        pills.append(
                            pill_html(
                                f"Temp: {agent.get('temperature', 0.7):.2f}", "slate"
                            )
                        )
                        pills.append(
                            pill_html(
                                f"Top-{agent.get('retrieval_limit', 10)} · min {agent.get('min_similarity_score', 0.3):.2f}",
                                "emerald"
                                if agent.get("use_knowledge_base", True)
                                else "slate",
                            )
                        )

                        desc = agent.get("description") or "No description provided."
                        st.markdown(
                            f'<div class="di-card-title">{escape_html(agent["name"])}</div>'
                            f'<div class="di-card-sub">{escape_html(desc)}</div>'
                            f'<div class="di-pills">{"".join(pills)}</div>',
                            unsafe_allow_html=True,
                        )
                        st.caption(
                            f"ID: `{aid[:8]}…` · Updated {format_timestamp(agent.get('updated_at'))}"
                        )

                        with st.expander("System Prompt", expanded=False):
                            st.code(agent["system_prompt"], language="markdown")

                        b1, b2, b3 = st.columns(3)
                        if b1.button(
                            "Chat",
                            key=f"ag_card_chat_{aid}",
                            type="primary" if is_active else "secondary",
                            **icon_kwargs(st.button, ":material/chat:"),
                            **stretch_kwargs(st.button),
                        ):
                            st.session_state.selected_agent_id = aid
                            st.session_state.chat_mode = "Agent"
                            st.session_state.active_view = "Chat"
                            reset_chat_state()
                            st.rerun()
                        if b2.button(
                            "Edit",
                            key=f"ag_card_edit_{aid}",
                            **icon_kwargs(st.button, ":material/edit:"),
                            **stretch_kwargs(st.button),
                        ):
                            st.session_state.editing_agent_id = aid
                            st.rerun()
                        if b3.button(
                            "Delete",
                            key=f"ag_card_del_{aid}",
                            **icon_kwargs(st.button, ":material/delete_outline:"),
                            **stretch_kwargs(st.button),
                        ):
                            request_delete_confirmation(
                                base_url, "agent", aid, agent["name"]
                            )

    with tab_create:
        with st.container(border=True):
            st.subheader("New AI Agent")
            _render_create_agent_form(base_url, knowledge_bases, kb_name_by_id)
