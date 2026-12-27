"""Chat workspace view for KB-scoped and Agent-scoped grounded Q&A."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

from doc_intelligence import get_logger
from ui.api import api_request, stream_chat_events
from ui.components import (
    render_sources,
    render_usage_footer,
    stretch_kwargs,
    sync_chat_settings_for_target,
)
from ui.styles import render_banner
from ui.views.chat_components import (
    render_agent_empty_state,
    render_chat_action_bar,
    render_empty_kb_notice,
    render_onboarding_landing,
    starter_prompts,
)

logger = get_logger(__name__)


def _resolve_chat_target(
    mode: str,
    active_kb: Optional[Dict[str, Any]],
    active_agent: Optional[Dict[str, Any]],
    docs_in_kb: List[Dict[str, Any]],
    kb_name_by_id: Dict[str, str],
) -> Tuple[str, str, str, str]:
    """Sync state and render banner for either Knowledge Base or Agent target."""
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
        return (
            active_kb["name"],
            active_kb.get("system_prompt")
            or "Using default Document Intelligence system prompt.",
            f"/api/v1/knowledge-bases/{active_kb['id']}/chat",
            f"Ask anything about '{active_kb['name']}'...",
        )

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
    return (
        active_agent["name"],
        active_agent["system_prompt"],
        f"/api/v1/agents/{active_agent['id']}/chat",
        f"Message '{active_agent['name']}'...",
    )


def _build_chat_payload(
    mode: str,
    prompt: str,
    docs_in_kb: List[Dict[str, Any]],
    active_agent: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if st.session_state.conversation_id:
        payload_messages = [{"role": "user", "content": prompt}]
    else:
        payload_messages = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
            if m.get("role") in ("user", "assistant") and m.get("content")
        ] + [{"role": "user", "content": prompt}]

    use_kb = bool(st.session_state.chat_use_kb)
    payload: Dict[str, Any] = {
        "messages": payload_messages,
        "conversation_id": st.session_state.conversation_id,
        "use_knowledge_base": use_kb,
        "temperature": float(st.session_state.chat_temperature),
        "stream": bool(st.session_state.chat_stream),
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
        if len(attached) > 1 and st.session_state.chat_agent_scope_kb in attached:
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

    return payload


def _pop_pending_user_message() -> None:
    if (
        st.session_state.messages
        and st.session_state.messages[-1].get("role") == "user"
    ):
        st.session_state.messages.pop()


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
        render_onboarding_landing(base_url)
        return
    if mode == "Agent" and not active_agent:
        render_agent_empty_state()
        return

    target_title, system_prompt_text, chat_path, input_placeholder = _resolve_chat_target(
        mode, active_kb, active_agent, docs_in_kb, kb_name_by_id
    )
    render_chat_action_bar(
        mode,
        target_title,
        system_prompt_text,
        docs_in_kb,
        active_agent,
        kb_name_by_id,
    )
    render_empty_kb_notice(mode, docs_in_kb, active_agent)

    if not st.session_state.messages:
        st.caption("Suggested prompts to get started:")
        suggestions = starter_prompts(mode, target_title, docs_in_kb)
        s_cols = st.columns(len(suggestions))
        for idx, (col, suggestion) in enumerate(zip(s_cols, suggestions)):
            if col.button(
                suggestion,
                key=f"starter_prompt_{idx}",
                **stretch_kwargs(st.button),
            ):
                st.session_state.pending_prompt = suggestion
                st.rerun()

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

    payload = _build_chat_payload(mode, prompt, docs_in_kb, active_agent)
    stream_mode = bool(payload.get("stream", True))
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
            except Exception as exc:
                _pop_pending_user_message()
                logger.error("Streaming error (%s): %s", chat_path, exc, exc_info=True)
                st.error(f"Streaming error: {exc}")
                return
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
                _pop_pending_user_message()
                return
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
