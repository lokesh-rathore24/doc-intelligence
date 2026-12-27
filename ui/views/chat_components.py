"""Modular UI panels, onboarding, and parameter controls for the Chat workspace."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from ui.api import api_request
from ui.components import (
    centered_columns,
    icon_kwargs,
    reset_chat_state,
    set_flash_toast,
    stretch_kwargs,
)
from ui.styles import render_empty_state


def build_markdown_transcript(
    title: str, messages: List[Dict[str, Any]]
) -> str:
    """Format conversation history and citations as downloadable Markdown."""
    lines: List[str] = [f"# {title} — Chat Transcript", ""]
    for msg in messages:
        role = "User" if msg.get("role") == "user" else "Assistant"
        lines.append(f"## {role}")
        lines.append(msg.get("content", ""))
        sources = msg.get("sources") or []
        if sources:
            lines.append("")
            lines.append("**Sources:**")
            for idx, src in enumerate(sources, 1):
                fname = src.get("document_filename") or "Unknown"
                cidx = src.get("chunk_index", "N/A")
                score = src.get("similarity_score")
                score_s = f"{score:.3f}" if isinstance(score, (int, float)) else "N/A"
                lines.append(f"{idx}. `{fname}` (chunk {cidx}, score {score_s})")
        lines.append("")
    return "\n".join(lines)


def starter_prompts(
    mode: str,
    target_name: str,
    docs_in_kb: List[Dict[str, Any]],
) -> List[str]:
    """Return contextual starter prompt suggestions for empty chats."""
    if mode == "Knowledge Base":
        prompts = [
            f"Summarize the key topics and takeaways in '{target_name}'.",
            "What important policies, procedures, or configurations are documented here?",
            "List any key metrics, SLAs, timelines, or action items mentioned.",
        ]
        if docs_in_kb:
            first_doc = docs_in_kb[0].get("filename", "")
            if first_doc:
                prompts[0] = f"Give me a concise executive summary of {first_doc}."
        return prompts

    return [
        "Introduce your capabilities and how you use your attached knowledge bases.",
        "Summarize the most important findings across the available documents.",
        "What guidelines, constraints, or action items should I know first?",
    ]


def render_onboarding_landing(base_url: str) -> None:
    """Render the welcome hero, 3-step guide, and 1-click Demo KB action."""
    st.markdown(
        """
        <div class="di-hero">
            <div class="di-hero-kicker">Open Document Intelligence Studio</div>
            <h1 class="di-hero-title">Turn Your Documents Into Searchable AI Knowledge</h1>
            <p class="di-hero-sub">
                Create an isolated Knowledge Base, upload PDFs, Markdown, Office docs, or images,
                and chat with grounded citations — open and ready out of the box.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s1, s2, s3 = st.columns(3)
    s1.markdown(
        """
        <div class="di-step-card">
            <div><span class="di-step-num">1</span><span class="di-step-title">Create Knowledge Base</span></div>
            <div class="di-step-body">Pick your LLM and embedding provider (Gemini, OpenAI, or custom endpoint).</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s2.markdown(
        """
        <div class="di-step-card">
            <div><span class="di-step-num">2</span><span class="di-step-title">Upload or Paste Docs</span></div>
            <div class="di-step-body">Automatic text extraction, smart chunking, OCR, and vector indexing.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s3.markdown(
        """
        <div class="di-step-card">
            <div><span class="di-step-num">3</span><span class="di-step-title">Chat &amp; Research</span></div>
            <div class="di-step-body">Hybrid search, reranking, multi-step agentic RAG, and source citations.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    render_empty_state(
        "No Knowledge Base Selected",
        "Create a knowledge base and upload documents to start asking grounded questions, or spin up a sample workspace below.",
    )
    _, b_demo, b_manage, _ = st.columns([0.5, 2, 2, 0.5])
    if b_demo.button(
        "Try Quickstart Demo KB",
        type="secondary",
        key="quickstart_demo_kb_btn",
        **icon_kwargs(st.button, ":material/bolt:"),
        **stretch_kwargs(st.button),
    ):
        created = api_request(
            base_url,
            "POST",
            "/api/v1/knowledge-bases",
            json={
                "name": "Quickstart Demo KB",
                "description": "Open sample workspace created from the landing studio.",
            },
        )
        if created:
            sample_note = (
                "# Document Intelligence Platform Overview\n\n"
                "Document Intelligence provides multi-tenant Knowledge Bases, hybrid semantic + keyword retrieval, "
                "configurable AI Agents, structured JSON extraction, and full source citations.\n\n"
                "## Key Capabilities\n"
                "- **Hybrid Search**: Combines vector cosine similarity with BM25 lexical matching via Reciprocal Rank Fusion.\n"
                "- **Agentic RAG**: Supports multi-step tool-calling research across one or multiple Knowledge Bases.\n"
                "- **Formats Supported**: PDF, DOCX, Markdown, HTML, CSV, JSON, YAML, plain text, and images."
            )
            api_request(
                base_url,
                "POST",
                f"/api/v1/knowledge-bases/{created['id']}/documents",
                files=[
                    (
                        "files",
                        (
                            "platform_overview.md",
                            sample_note.encode("utf-8"),
                            "text/markdown",
                        ),
                    )
                ],
            )
            st.session_state.selected_kb_id = created["id"]
            st.session_state.chat_mode = "Knowledge Base"
            reset_chat_state()
            set_flash_toast(
                "Created 'Quickstart Demo KB' with sample guide!",
                icon=":material/bolt:",
            )
            st.rerun()

    if b_manage.button(
        "Create or Manage Knowledge Bases",
        type="primary",
        **icon_kwargs(st.button, ":material/library_books:"),
        **stretch_kwargs(st.button),
    ):
        st.session_state.active_view = "Knowledge Bases"
        st.rerun()


def render_agent_empty_state() -> None:
    """Render empty state when Agent chat mode has no selected agent."""
    render_empty_state(
        "No AI Agent Selected",
        "Create a reusable Agent with a custom system prompt and bind one or more Knowledge Bases.",
    )
    _, c2, _ = st.columns([1, 2, 1])
    if c2.button(
        "Create or Manage Agents",
        type="primary",
        **icon_kwargs(st.button, ":material/smart_toy:"),
        **stretch_kwargs(st.button),
    ):
        st.session_state.active_view = "Agents"
        st.rerun()


def render_parameters_popover(
    mode: str,
    docs_in_kb: List[Dict[str, Any]],
    active_agent: Optional[Dict[str, Any]],
    kb_name_by_id: Dict[str, str],
) -> None:
    """Render Chat generation, retrieval strategy, and model override controls."""
    container = (
        st.popover(
            "Parameters",
            **icon_kwargs(st.popover, ":material/tune:"),
            **stretch_kwargs(st.popover),
        )
        if hasattr(st, "popover")
        else st.expander("Chat Parameters", expanded=False)
    )
    with container:
        st.markdown("**Response & RAG**")
        c1, c2 = st.columns(2)
        c1.toggle("Stream responses", key="chat_stream")
        c2.toggle("Use Knowledge Base (RAG)", key="chat_use_kb")
        st.slider("Temperature", 0.0, 2.0, step=0.05, key="chat_temperature")

        if st.session_state.chat_use_kb:
            st.divider()
            st.markdown("**Retrieval & Strategy**")
            st.session_state.chat_limit = int(min(100, max(1, st.session_state.chat_limit)))
            st.session_state.chat_max_per_doc = int(
                min(50, max(1, st.session_state.chat_max_per_doc))
            )
            st.selectbox(
                "Search Mode",
                options=["hybrid", "vector", "keyword"],
                key="chat_search_mode",
            )
            s1, s2 = st.columns(2)
            s1.toggle("Rerank Results", key="chat_rerank")
            s2.toggle("Rewrite Query", key="chat_rewrite_query")
            st.slider(
                "Neighbor Context Window",
                0,
                3,
                step=1,
                key="chat_expand_neighbors",
                help="Include adjacent chunks before and after each matched passage.",
            )
            a1, a2 = st.columns(2)
            a1.toggle(
                "Agentic Research",
                key="chat_agentic",
                help="Allow multi-step tool-calling search across documents before answering.",
            )
            if st.session_state.chat_agentic:
                a2.slider("Max Steps", 1, 8, step=1, key="chat_max_agent_steps")

            st.divider()
            st.markdown("**Retrieval Tuning**")
            st.slider("Max retrieved chunks (limit)", 1, 100, step=1, key="chat_limit")
            r1, r2 = st.columns(2)
            r1.slider("Min similarity score", 0.0, 1.0, step=0.05, key="chat_min_score")
            r2.number_input(
                "Max chunks / doc", min_value=1, max_value=50, step=1, key="chat_max_per_doc"
            )

            if mode == "Knowledge Base":
                valid_doc_ids = {d["id"] for d in docs_in_kb}
                if st.session_state.chat_doc_filter:
                    st.session_state.chat_doc_filter = [
                        did for did in st.session_state.chat_doc_filter if did in valid_doc_ids
                    ]
                if docs_in_kb:
                    doc_map = {d["id"]: d["filename"] for d in docs_in_kb}
                    st.multiselect(
                        "Restrict to documents (optional)",
                        options=list(doc_map.keys()),
                        format_func=lambda did: doc_map.get(did, did),
                        key="chat_doc_filter",
                    )
            elif mode == "Agent" and active_agent:
                attached_kbs = active_agent.get("knowledge_base_ids", [])
                if (
                    len(attached_kbs) <= 1
                    or st.session_state.chat_agent_scope_kb not in attached_kbs
                ):
                    st.session_state.chat_agent_scope_kb = None
                if len(attached_kbs) > 1:
                    scope_opts = [None] + attached_kbs
                    st.selectbox(
                        "Scope to Knowledge Base",
                        options=scope_opts,
                        format_func=lambda kid: (
                            "All attached KBs"
                            if kid is None
                            else kb_name_by_id.get(kid, kid)
                        ),
                        key="chat_agent_scope_kb",
                    )

        st.divider()
        st.markdown("**Model Override (Optional)**")
        o1, o2 = st.columns(2)
        o1.selectbox(
            "Provider",
            options=["Default", "openai", "gemini", "anthropic"],
            key="chat_override_provider",
        )
        o2.number_input(
            "Max tokens (0 = default)",
            min_value=0,
            max_value=32768,
            step=128,
            key="chat_max_tokens",
        )
        st.text_input(
            "Model name override",
            placeholder="Leave blank to use KB / Agent default",
            key="chat_override_model",
        )


def render_chat_action_bar(
    mode: str,
    target_title: str,
    system_prompt_text: str,
    docs_in_kb: List[Dict[str, Any]],
    active_agent: Optional[Dict[str, Any]],
    kb_name_by_id: Dict[str, str],
) -> None:
    """Render top action controls: Parameters, System Prompt, Quick Nav, and Export."""
    bar_cols = st.columns([1.3, 1.3, 1.4, 1.3])
    with bar_cols[0]:
        render_parameters_popover(mode, docs_in_kb, active_agent, kb_name_by_id)

    with bar_cols[1]:
        prompt_container = (
            st.popover(
                "System Prompt",
                **icon_kwargs(st.popover, ":material/psychology:"),
                **stretch_kwargs(st.popover),
            )
            if hasattr(st, "popover")
            else st.expander("System Prompt", expanded=False)
        )
        with prompt_container:
            st.code(system_prompt_text, language="markdown")

    with bar_cols[2]:
        if mode == "Knowledge Base":
            if st.button(
                "Manage Docs",
                key="chat_goto_docs_btn",
                **icon_kwargs(st.button, ":material/upload_file:"),
                **stretch_kwargs(st.button),
            ):
                st.session_state.active_view = "Documents"
                st.rerun()
        elif active_agent is not None:
            if st.button(
                "Edit Agent",
                key="chat_goto_agent_btn",
                **icon_kwargs(st.button, ":material/edit:"),
                **stretch_kwargs(st.button),
            ):
                st.session_state.editing_agent_id = active_agent["id"]
                st.session_state.active_view = "Agents"
                st.rerun()

    with bar_cols[3]:
        has_msgs = bool(st.session_state.messages)
        st.download_button(
            "Export Chat",
            data=build_markdown_transcript(target_title, st.session_state.messages),
            file_name=f"{target_title.lower().replace(' ', '_')}_chat.md",
            mime="text/markdown",
            disabled=not has_msgs,
            **icon_kwargs(st.download_button, ":material/download:"),
            **stretch_kwargs(st.download_button),
        )


def render_empty_kb_notice(
    mode: str,
    docs_in_kb: List[Dict[str, Any]],
    active_agent: Optional[Dict[str, Any]],
) -> None:
    """Warn softly when RAG is active on a KB or Agent without indexed docs."""
    if mode == "Knowledge Base" and not docs_in_kb and st.session_state.chat_use_kb:
        g1, g2 = centered_columns([4, 1.4])
        g1.info(
            "This Knowledge Base has no documents yet. Upload files or disable RAG in Parameters for direct LLM chat."
        )
        if g2.button(
            "Upload Now",
            type="primary",
            key="chat_empty_kb_upload_btn",
            **icon_kwargs(st.button, ":material/upload:"),
            **stretch_kwargs(st.button),
        ):
            st.session_state.active_view = "Documents"
            st.rerun()
    elif (
        mode == "Agent"
        and active_agent is not None
        and not active_agent.get("knowledge_base_ids")
        and st.session_state.chat_use_kb
    ):
        g1, g2 = centered_columns([4, 1.4])
        g1.info(
            "This Agent has no Knowledge Bases attached. Attach one in Agents Studio to enable grounded retrieval."
        )
        if g2.button(
            "Attach KBs",
            type="primary",
            key="chat_empty_agent_kb_btn",
            **icon_kwargs(st.button, ":material/link:"),
            **stretch_kwargs(st.button),
        ):
            st.session_state.editing_agent_id = active_agent["id"]
            st.session_state.active_view = "Agents"
            st.rerun()
