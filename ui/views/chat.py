"""Chat workspace view for KB-scoped and Agent-scoped grounded Q&A."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from doc_intelligence import get_logger
from ui.api import api_request, stream_chat_events
from ui.components import (
    centered_columns,
    icon_kwargs,
    render_sources,
    render_usage_footer,
    reset_chat_state,
    set_flash_toast,
    stretch_kwargs,
    sync_chat_settings_for_target,
)
from ui.styles import render_banner, render_empty_state

logger = get_logger(__name__)


def _build_markdown_transcript(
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


def _starter_prompts(
    mode: str,
    target_name: str,
    docs_in_kb: List[Dict[str, Any]],
) -> List[str]:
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
        f"Introduce your capabilities and how you use your attached knowledge bases.",
        "Summarize the most important findings across the available documents.",
        "What guidelines, constraints, or action items should I know first?",
    ]


def _render_parameters_popover(
    mode: str,
    docs_in_kb: List[Dict[str, Any]],
    active_agent: Optional[Dict[str, Any]],
    kb_name_by_id: Dict[str, str],
) -> None:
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
                a2.slider(
                    "Max Steps",
                    1,
                    8,
                    step=1,
                    key="chat_max_agent_steps",
                )

            st.divider()
            st.markdown("**Retrieval Tuning**")
            st.slider("Max retrieved chunks (limit)", 1, 100, step=1, key="chat_limit")
            r1, r2 = st.columns(2)
            r1.slider(
                "Min similarity score", 0.0, 1.0, step=0.05, key="chat_min_score"
            )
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


def render_chat_view(
    base_url: str,
    *,
    knowledge_bases: List[Dict[str, Any]],
    agents: List[Dict[str, Any]],
    kb_name_by_id: Dict[str, str],
    active_kb: Optional[Dict[str, Any]],
    active_agent: Optional[Dict[str, Any]],
    docs_in_kb: List[Dict[str, Any]],
) -> None:
    """Render the main Chat Workspace view."""
    mode = st.session_state.chat_mode

    if mode == "Knowledge Base" and not active_kb:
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
        b_left, b_demo, b_manage, b_right = st.columns([0.5, 2, 2, 0.5])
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
        return

    if mode == "Agent" and not active_agent:
        render_empty_state(
            "No AI Agent Selected",
            "Create a reusable Agent with a custom system prompt and bind one or more Knowledge Bases.",
        )
        c1, c2, c3 = st.columns([1, 2, 1])
        if c2.button(
            "Create or Manage Agents",
            type="primary",
            **icon_kwargs(st.button, ":material/smart_toy:"),
            **stretch_kwargs(st.button),
        ):
            st.session_state.active_view = "Agents"
            st.rerun()
        return

    if mode == "Knowledge Base" and active_kb is not None:
        sync_chat_settings_for_target(f"kb:{active_kb['id']}")
        ready_count = sum(1 for d in docs_in_kb if d.get("status") == "ready")
        pills = [
            ("Knowledge Base", "indigo"),
            (
                f"LLM: {active_kb.get('llm_provider', 'openai')}/{active_kb.get('llm_model', '')}",
                "slate",
            ),
            (
                f"Embed: {active_kb.get('embedding_provider', 'openai')}/{active_kb.get('embedding_model', '')}",
                "slate",
            ),
            (
                f"{ready_count}/{len(docs_in_kb)} docs ready",
                "emerald" if ready_count > 0 else "amber",
            ),
        ]
        if st.session_state.chat_doc_filter:
            pills.append(
                (f"Filtered: {len(st.session_state.chat_doc_filter)} doc(s)", "indigo")
            )
        if st.session_state.chat_use_kb:
            pills.append((f"Search: {st.session_state.chat_search_mode}", "slate"))
        if st.session_state.chat_agentic:
            pills.append(("Agentic Mode", "indigo"))
        if st.session_state.chat_rerank:
            pills.append(("Rerank On", "indigo"))
        render_banner(
            active_kb["name"],
            subtitle=active_kb.get("description"),
            pills=pills,
        )
        target_title = active_kb["name"]
        system_prompt_text = (
            active_kb.get("system_prompt")
            or "Using default Document Intelligence system prompt."
        )
        chat_path = f"/api/v1/knowledge-bases/{active_kb['id']}/chat"
        input_placeholder = f"Ask anything about '{active_kb['name']}'..."

    else:
        assert active_agent is not None
        sync_chat_settings_for_target(
            f"agent:{active_agent['id']}",
            temperature=float(active_agent.get("temperature", 0.7)),
            use_kb=bool(active_agent.get("use_knowledge_base", True)),
            limit=int(active_agent.get("retrieval_limit", 10)),
            min_score=float(active_agent.get("min_similarity_score", 0.30)),
            max_per_doc=int(active_agent.get("max_per_document") or 3),
        )
        kb_names = [
            kb_name_by_id.get(kid, kid)
            for kid in active_agent.get("knowledge_base_ids", [])
        ]
        llm_label = (
            f"{active_agent.get('llm_provider') or 'inherit'}/"
            f"{active_agent.get('llm_model') or 'default'}"
        )
        pills = [
            ("AI Agent", "indigo"),
            (f"LLM: {llm_label}", "slate"),
            (
                f"KBs: {', '.join(kb_names)}" if kb_names else "No KBs attached",
                "emerald" if kb_names else "amber",
            ),
            (
                "RAG On" if st.session_state.chat_use_kb else "Direct LLM",
                "indigo" if st.session_state.chat_use_kb else "slate",
            ),
        ]
        if st.session_state.chat_agentic:
            pills.append(("Agentic Mode", "indigo"))
        render_banner(
            active_agent["name"],
            subtitle=active_agent.get("description"),
            pills=pills,
        )
        target_title = active_agent["name"]
        system_prompt_text = active_agent["system_prompt"]
        chat_path = f"/api/v1/agents/{active_agent['id']}/chat"
        input_placeholder = f"Message '{active_agent['name']}'..."

    # Compact Action Bar
    bar_cols = st.columns([1.3, 1.3, 1.4, 1.3])
    with bar_cols[0]:
        _render_parameters_popover(mode, docs_in_kb, active_agent, kb_name_by_id)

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
        else:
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
            data=_build_markdown_transcript(target_title, st.session_state.messages),
            file_name=f"{target_title.lower().replace(' ', '_')}_chat.md",
            mime="text/markdown",
            disabled=not has_msgs,
            **icon_kwargs(st.download_button, ":material/download:"),
            **stretch_kwargs(st.download_button),
        )

    # Helpful contextual guidance when KB/Agent has no documents yet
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

    # Empty conversation starter prompts
    if not st.session_state.messages:
        st.caption("Suggested prompts to get started:")
        suggestions = _starter_prompts(mode, target_title, docs_in_kb)
        s_cols = st.columns(len(suggestions))
        for idx, (col, suggestion) in enumerate(zip(s_cols, suggestions)):
            if col.button(
                suggestion,
                key=f"starter_prompt_{idx}",
                **stretch_kwargs(st.button),
            ):
                st.session_state.pending_prompt = suggestion
                st.rerun()

    # Render message history
    expand_latest = bool(st.session_state.pop("_expand_latest_sources", False))
    total_msgs = len(st.session_state.messages)
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_sources(
                    msg.get("sources", []),
                    kb_name_by_id=kb_name_by_id,
                    expanded=(expand_latest and idx == total_msgs - 1),
                )
                render_usage_footer(
                    msg.get("usage"),
                    provider=msg.get("provider"),
                    model=msg.get("model"),
                )

    typed_prompt = st.chat_input(input_placeholder)
    queued_prompt = st.session_state.pop("pending_prompt", None)
    prompt = typed_prompt or queued_prompt
    if not prompt:
        return

    with st.chat_message("user"):
        st.markdown(prompt)

    # When conversation_id exists, backend loads DB history automatically
    if st.session_state.conversation_id:
        payload_messages = [{"role": "user", "content": prompt}]
    else:
        payload_messages = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
            if m.get("role") in ("user", "assistant") and m.get("content")
        ] + [{"role": "user", "content": prompt}]

    use_kb = bool(st.session_state.chat_use_kb)
    stream_mode = bool(st.session_state.chat_stream)
    payload: Dict[str, Any] = {
        "messages": payload_messages,
        "conversation_id": st.session_state.conversation_id,
        "use_knowledge_base": use_kb,
        "temperature": float(st.session_state.chat_temperature),
        "stream": stream_mode,
        "limit": int(st.session_state.chat_limit),
        "min_score": float(st.session_state.chat_min_score),
        "max_per_document": int(st.session_state.chat_max_per_doc),
        "search_mode": str(st.session_state.chat_search_mode or "hybrid"),
        "rerank": bool(st.session_state.chat_rerank),
        "expand_neighbors": int(st.session_state.chat_expand_neighbors or 0),
        "rewrite_query": bool(st.session_state.chat_rewrite_query),
        "agentic": bool(st.session_state.chat_agentic),
        "max_agent_steps": int(st.session_state.chat_max_agent_steps or 4),
    }

    if mode == "Knowledge Base" and use_kb and st.session_state.chat_doc_filter:
        valid_ids = {d["id"] for d in docs_in_kb}
        filtered_ids = [did for did in st.session_state.chat_doc_filter if did in valid_ids]
        if filtered_ids:
            payload["filters"] = {"document_ids": filtered_ids}
    if mode == "Agent" and use_kb and active_agent and st.session_state.chat_agent_scope_kb:
        attached = active_agent.get("knowledge_base_ids", [])
        if (
            len(attached) > 1
            and st.session_state.chat_agent_scope_kb in attached
        ):
            payload["knowledge_base_id"] = st.session_state.chat_agent_scope_kb

    override_provider = st.session_state.chat_override_provider
    if override_provider and override_provider != "Default":
        payload["llm_provider"] = override_provider
    override_model = (st.session_state.chat_override_model or "").strip()
    if override_model:
        payload["llm_model"] = override_model
    max_tokens = int(st.session_state.chat_max_tokens or 0)
    if max_tokens > 0:
        payload["max_tokens"] = max_tokens

    was_new_conv = st.session_state.conversation_id is None
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        if stream_mode:
            try:
                answer = st.write_stream(
                    stream_chat_events(base_url, chat_path, payload)
                )
                meta = st.session_state.get("_last_stream_meta", {})
                st.session_state.conversation_id = meta.get(
                    "conversation_id", st.session_state.conversation_id
                )
                sources = meta.get("sources") or []
                usage = meta.get("usage")
                render_sources(sources, kb_name_by_id=kb_name_by_id, expanded=True)
                msg_provider = payload.get("llm_provider")
                msg_model = payload.get("llm_model")
                render_usage_footer(usage, provider=msg_provider, model=msg_model)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "usage": usage,
                        "provider": msg_provider,
                        "model": msg_model,
                    }
                )
                if was_new_conv and st.session_state.conversation_id:
                    st.session_state._expand_latest_sources = True
                    st.rerun()
            except Exception as exc:
                if (
                    st.session_state.messages
                    and st.session_state.messages[-1].get("role") == "user"
                ):
                    st.session_state.messages.pop()
                logger.error("Streaming error (%s): %s", chat_path, exc, exc_info=True)
                st.error(f"Streaming error: {exc}")
        else:
            with st.spinner("Generating response..."):
                resp = api_request(
                    base_url,
                    "POST",
                    chat_path,
                    json=payload,
                    timeout=120,
                )
            if not resp:
                if (
                    st.session_state.messages
                    and st.session_state.messages[-1].get("role") == "user"
                ):
                    st.session_state.messages.pop()
            else:
                st.session_state.conversation_id = resp["conversation_id"]
                answer = resp["message"]["content"]
                sources = resp.get("sources", [])
                usage = resp.get("usage")
                st.markdown(answer)
                render_sources(sources, kb_name_by_id=kb_name_by_id, expanded=True)
                msg_provider = payload.get("llm_provider")
                msg_model = payload.get("llm_model")
                render_usage_footer(usage, provider=msg_provider, model=msg_model)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "usage": usage,
                        "provider": msg_provider,
                        "model": msg_model,
                    }
                )
                if was_new_conv and st.session_state.conversation_id:
                    st.session_state._expand_latest_sources = True
                    st.rerun()
