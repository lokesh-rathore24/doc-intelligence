"""
Document Intelligence Studio - Streamlit UI

Run with:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import requests
import streamlit as st

from doc_intelligence import configure_logging, get_logger

configure_logging(configure_root=True)
logger = get_logger(__name__)

st.set_page_config(
    page_title="Document Intelligence",
    page_icon="📚",
    layout="wide",
)

# ------------------------------------------------------------------
# Session State Defaults
# ------------------------------------------------------------------
for key, default in (
    ("chat_mode", "Knowledge Base"),
    ("selected_kb_id", None),
    ("selected_agent_id", None),
    ("conversation_id", None),
    ("messages", []),
    ("conversation_history", []),
):
    if key not in st.session_state:
        st.session_state[key] = default


def _reset_chat_state() -> None:
    st.session_state.conversation_id = None
    st.session_state.messages = []
    st.session_state.conversation_history = []


def api_request(
    base_url: str,
    method: str,
    path: str,
    *,
    timeout: int = 30,
    **kwargs,
) -> Optional[Any]:
    url = f"{base_url.rstrip('/')}{path}"
    try:
        resp = requests.request(method, url, timeout=timeout, **kwargs)
        resp.raise_for_status()
        if resp.content:
            return resp.json()
        return {}
    except requests.exceptions.RequestException as exc:
        detail = str(exc)
        if getattr(exc, "response", None) is not None:
            try:
                detail = exc.response.json().get("detail", detail)
            except Exception:
                detail = exc.response.text or detail
        st.error(f"API error: {detail}")
        logger.error("API request failed (%s %s): %s", method, path, detail)
        return None


def stream_chat_events(
    base_url: str, path: str, payload: Dict[str, Any]
):
    """Yield text deltas from SSE stream and store final metadata in session_state."""
    url = f"{base_url.rstrip('/')}{path}"
    st.session_state._last_stream_meta = {}
    with requests.post(url, json=payload, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data: "):
                continue
            chunk = json.loads(raw_line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            if chunk.get("delta"):
                yield chunk["delta"]
            if chunk.get("done"):
                st.session_state._last_stream_meta = chunk


def render_sources(sources: List[Dict[str, Any]], expanded: bool = False) -> None:
    if not sources:
        return
    with st.expander(f"📎 Sources ({len(sources)})", expanded=expanded):
        for idx, src in enumerate(sources, 1):
            score = src.get("similarity_score")
            score_str = f"{score:.3f}" if isinstance(score, (int, float)) else "N/A"
            st.markdown(
                f"**{idx}. {src.get('document_filename', 'Unknown')}** "
                f"(chunk `{src.get('chunk_index', 'N/A')}`, score `{score_str}`)"
            )
            if src.get("text_preview"):
                st.caption(src["text_preview"])


def render_usage(usage: Optional[Dict[str, int]]) -> None:
    if not usage:
        return
    with st.expander("📊 Token Usage", expanded=False):
        cols = st.columns(3)
        cols[0].metric("Prompt", usage.get("prompt_tokens", 0))
        cols[1].metric("Completion", usage.get("completion_tokens", 0))
        cols[2].metric("Total", usage.get("total_tokens", 0))


def render_conversation_picker(
    base_url: str, list_path: str
) -> None:
    st.divider()
    st.header("💬 Conversations")
    conv_resp = api_request(base_url, "GET", list_path)
    convs = conv_resp.get("conversations", []) if conv_resp else []

    if st.button("🆕 New Chat", use_container_width=True):
        _reset_chat_state()
        st.rerun()

    if convs:
        conv_options = [None] + [c["conversation_id"] for c in convs]
        conv_labels = {
            c["conversation_id"]: f"{(c.get('title') or c['preview'])[:32]} ({c['message_count']})"
            for c in convs
        }
        conv_labels[None] = "— Select previous chat —"
        idx = (
            conv_options.index(st.session_state.conversation_id)
            if st.session_state.conversation_id in conv_options
            else 0
        )
        picked = st.selectbox(
            "History",
            options=conv_options,
            index=idx,
            format_func=lambda cid: conv_labels.get(cid, str(cid)),
        )
        if picked and picked != st.session_state.conversation_id:
            detail = api_request(
                base_url, "GET", f"/api/v1/conversations/{picked}"
            )
            if detail:
                st.session_state.conversation_id = picked
                msgs = detail.get("messages", [])
                st.session_state.messages = [
                    {
                        "role": m["role"],
                        "content": m["content"],
                        "sources": (m.get("metadata") or {}).get("sources", []),
                        "usage": (m.get("metadata") or {}).get("usage"),
                    }
                    for m in msgs
                ]
                st.session_state.conversation_history = [
                    {"role": m["role"], "content": m["content"]} for m in msgs
                ]
                st.rerun()


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.header("🔌 Connection")
    API_BASE_URL = st.text_input("API Base URL", value="http://localhost:8000")

    mode = st.radio(
        "Workspace Mode",
        options=["Knowledge Base", "Agent"],
        index=0 if st.session_state.chat_mode == "Knowledge Base" else 1,
        horizontal=True,
    )
    if mode != st.session_state.chat_mode:
        st.session_state.chat_mode = mode
        _reset_chat_state()
        st.rerun()

    kb_data = api_request(API_BASE_URL, "GET", "/api/v1/knowledge-bases")
    knowledge_bases: List[Dict[str, Any]] = (
        kb_data.get("knowledge_bases", []) if kb_data else []
    )
    kb_name_by_id = {kb["id"]: kb["name"] for kb in knowledge_bases}

    active_kb: Optional[Dict[str, Any]] = None
    active_agent: Optional[Dict[str, Any]] = None
    docs_in_kb: List[Dict[str, Any]] = []
    selected_doc_ids: List[str] = []
    agent_scope_kb_id: Optional[str] = None
    temperature = 0.7
    use_kb = True
    stream_mode = True

    if mode == "Knowledge Base":
        st.divider()
        st.header("📚 Knowledge Bases")

        with st.expander(
            "➕ Create Knowledge Base", expanded=not bool(knowledge_bases)
        ):
            with st.form("create_kb_form", clear_on_submit=True):
                new_name = st.text_input(
                    "Name", placeholder="e.g. Product Contracts"
                )
                new_desc = st.text_input(
                    "Description", placeholder="Optional description"
                )
                new_prompt = st.text_area(
                    "Custom System Prompt (optional)",
                    placeholder="Leave blank to use default Document Intelligence prompt",
                    height=80,
                )
                col_a, col_b = st.columns(2)
                new_strategy = col_a.selectbox(
                    "Chunking", options=["recursive", "llm"], index=0
                )
                new_llm_provider = col_b.selectbox(
                    "LLM Provider", options=["openai", "gemini"], index=0
                )
                col_c, col_d = st.columns(2)
                new_emb_provider = col_c.selectbox(
                    "Embedding Provider", options=["openai", "gemini"], index=0
                )
                new_model = col_d.text_input(
                    "LLM Model (optional)",
                    placeholder="gpt-3.5-turbo / gemini-2.5-flash",
                )
                new_emb_model = st.text_input(
                    "Embedding Model (optional)",
                    placeholder="text-embedding-3-small / gemini-embedding-001",
                )
                if st.form_submit_button("Create Knowledge Base"):
                    if not new_name.strip():
                        st.warning("Knowledge base name is required.")
                    else:
                        created = api_request(
                            API_BASE_URL,
                            "POST",
                            "/api/v1/knowledge-bases",
                            json={
                                "name": new_name.strip(),
                                "description": new_desc.strip() or None,
                                "system_prompt": new_prompt.strip() or None,
                                "chunking_strategy": new_strategy,
                                "llm_provider": new_llm_provider,
                                "llm_model": new_model.strip() or None,
                                "embedding_provider": new_emb_provider,
                                "embedding_model": new_emb_model.strip() or None,
                            },
                        )
                        if created:
                            st.session_state.selected_kb_id = created["id"]
                            _reset_chat_state()
                            st.success(f"Created '{created['name']}'")
                            st.rerun()

        if knowledge_bases:
            kb_ids = [kb["id"] for kb in knowledge_bases]
            kb_labels = {
                kb["id"]: f"{kb['name']} ({kb.get('document_count', 0)} docs)"
                for kb in knowledge_bases
            }
            default_idx = (
                kb_ids.index(st.session_state.selected_kb_id)
                if st.session_state.selected_kb_id in kb_ids
                else 0
            )
            chosen_kb_id = st.selectbox(
                "Active Knowledge Base",
                options=kb_ids,
                index=default_idx,
                format_func=lambda k: kb_labels.get(k, k),
            )
            if chosen_kb_id != st.session_state.selected_kb_id:
                st.session_state.selected_kb_id = chosen_kb_id
                _reset_chat_state()
                st.rerun()

            active_kb = next(
                (kb for kb in knowledge_bases if kb["id"] == chosen_kb_id), None
            )

            if st.button("🗑️ Delete Active KB", use_container_width=True):
                if api_request(
                    API_BASE_URL,
                    "DELETE",
                    f"/api/v1/knowledge-bases/{chosen_kb_id}",
                ):
                    st.session_state.selected_kb_id = None
                    _reset_chat_state()
                    st.rerun()
        else:
            st.info("Create a knowledge base above to start uploading documents.")

        if active_kb:
            st.divider()
            st.header("📄 Upload Documents")
            uploads = st.file_uploader(
                "Add files to active KB",
                type=[
                    "pdf",
                    "md",
                    "markdown",
                    "txt",
                    "csv",
                    "html",
                    "htm",
                    "json",
                    "docx",
                ],
                accept_multiple_files=True,
            )
            if uploads and st.button("⬆️ Upload & Index", use_container_width=True):
                files_payload = [
                    (
                        "files",
                        (f.name, f.getvalue(), f.type or "application/octet-stream"),
                    )
                    for f in uploads
                ]
                with st.spinner(f"Indexing {len(uploads)} document(s)..."):
                    res = api_request(
                        API_BASE_URL,
                        "POST",
                        f"/api/v1/knowledge-bases/{active_kb['id']}/documents",
                        files=files_payload,
                        timeout=180,
                    )
                if res:
                    st.success(f"Uploaded {res.get('uploaded', 0)} document(s).")
                    st.rerun()

            docs_resp = api_request(
                API_BASE_URL,
                "GET",
                f"/api/v1/knowledge-bases/{active_kb['id']}/documents",
            )
            docs_in_kb = docs_resp.get("documents", []) if docs_resp else []

            with st.expander(f"📂 Documents ({len(docs_in_kb)})", expanded=False):
                if not docs_in_kb:
                    st.caption("No documents uploaded yet.")
                for doc in docs_in_kb:
                    c1, c2 = st.columns([4, 1])
                    c1.markdown(
                        f"**{doc['filename']}**  \n"
                        f"`{doc['status']}` · {doc.get('chunk_count', 0)} chunks"
                    )
                    if c2.button(
                        "✖", key=f"del_doc_{doc['id']}", help="Delete document"
                    ):
                        if api_request(
                            API_BASE_URL,
                            "DELETE",
                            f"/api/v1/knowledge-bases/{active_kb['id']}/documents/{doc['id']}",
                        ):
                            st.rerun()

            st.divider()
            st.header("⚙️ Chat Settings")
            temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
            use_kb = st.toggle("Use Knowledge Base (RAG)", value=True)
            stream_mode = st.toggle("Stream Responses", value=True)
            if docs_in_kb and use_kb:
                doc_map = {d["id"]: d["filename"] for d in docs_in_kb}
                selected_doc_ids = st.multiselect(
                    "Filter to specific documents (optional)",
                    options=list(doc_map.keys()),
                    format_func=lambda did: doc_map.get(did, did),
                )

            render_conversation_picker(
                API_BASE_URL,
                f"/api/v1/knowledge-bases/{active_kb['id']}/conversations",
            )

    else:
        st.divider()
        st.header("🤖 Agents")

        agent_data = api_request(API_BASE_URL, "GET", "/api/v1/agents")
        agents: List[Dict[str, Any]] = (
            agent_data.get("agents", []) if agent_data else []
        )

        with st.expander("➕ Create Agent", expanded=not bool(agents)):
            with st.form("create_agent_form", clear_on_submit=True):
                ag_name = st.text_input("Agent Name", placeholder="e.g. Legal Reviewer")
                ag_desc = st.text_input(
                    "Description", placeholder="Optional role description"
                )
                ag_prompt = st.text_area(
                    "System Prompt",
                    placeholder="You are a legal analyst. Cite exact contract clauses...",
                    height=110,
                )
                ag_kbs = st.multiselect(
                    "Attach Knowledge Base(s)",
                    options=[kb["id"] for kb in knowledge_bases],
                    format_func=lambda k: kb_name_by_id.get(k, k),
                )
                c_p, c_m = st.columns(2)
                ag_provider = c_p.selectbox(
                    "LLM Provider",
                    options=["inherit", "openai", "gemini"],
                    index=0,
                )
                ag_model = c_m.text_input(
                    "LLM Model (optional)",
                    placeholder="gpt-3.5-turbo / gemini-2.5-flash",
                )
                ag_temp = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
                ag_use_kb = st.checkbox("Use Knowledge Base (RAG)", value=True)
                if st.form_submit_button("Create Agent"):
                    if not ag_name.strip() or not ag_prompt.strip():
                        st.warning("Agent name and system prompt are required.")
                    else:
                        created = api_request(
                            API_BASE_URL,
                            "POST",
                            "/api/v1/agents",
                            json={
                                "name": ag_name.strip(),
                                "description": ag_desc.strip() or None,
                                "system_prompt": ag_prompt.strip(),
                                "knowledge_base_ids": ag_kbs,
                                "llm_provider": (
                                    None if ag_provider == "inherit" else ag_provider
                                ),
                                "llm_model": ag_model.strip() or None,
                                "temperature": ag_temp,
                                "use_knowledge_base": ag_use_kb,
                            },
                        )
                        if created:
                            st.session_state.selected_agent_id = created["id"]
                            _reset_chat_state()
                            st.success(f"Created agent '{created['name']}'")
                            st.rerun()

        if agents:
            ag_ids = [a["id"] for a in agents]
            ag_labels = {
                a["id"]: f"{a['name']} ({len(a.get('knowledge_base_ids', []))} KB)"
                for a in agents
            }
            default_ag_idx = (
                ag_ids.index(st.session_state.selected_agent_id)
                if st.session_state.selected_agent_id in ag_ids
                else 0
            )
            chosen_ag_id = st.selectbox(
                "Active Agent",
                options=ag_ids,
                index=default_ag_idx,
                format_func=lambda aid: ag_labels.get(aid, aid),
            )
            if chosen_ag_id != st.session_state.selected_agent_id:
                st.session_state.selected_agent_id = chosen_ag_id
                _reset_chat_state()
                st.rerun()

            active_agent = next(
                (a for a in agents if a["id"] == chosen_ag_id), None
            )

            if active_agent:
                with st.expander("✏️ Edit Active Agent", expanded=False):
                    with st.form("edit_agent_form"):
                        ed_prompt = st.text_area(
                            "System Prompt",
                            value=active_agent["system_prompt"],
                            height=110,
                        )
                        ed_kbs = st.multiselect(
                            "Knowledge Base(s)",
                            options=[kb["id"] for kb in knowledge_bases],
                            default=[
                                k
                                for k in active_agent.get("knowledge_base_ids", [])
                                if k in kb_name_by_id
                            ],
                            format_func=lambda k: kb_name_by_id.get(k, k),
                        )
                        provider_opts = ["inherit", "openai", "gemini"]
                        cur_provider = active_agent.get("llm_provider") or "inherit"
                        ep, em = st.columns(2)
                        ed_provider = ep.selectbox(
                            "LLM Provider",
                            options=provider_opts,
                            index=(
                                provider_opts.index(cur_provider)
                                if cur_provider in provider_opts
                                else 0
                            ),
                        )
                        ed_model = em.text_input(
                            "LLM Model (optional)",
                            value=active_agent.get("llm_model") or "",
                        )
                        ed_temp = st.slider(
                            "Temperature",
                            0.0,
                            2.0,
                            float(active_agent.get("temperature", 0.7)),
                            0.1,
                        )
                        ed_use_kb = st.checkbox(
                            "Use Knowledge Base (RAG)",
                            value=bool(active_agent.get("use_knowledge_base", True)),
                        )
                        if st.form_submit_button("Save Agent Changes"):
                            updated = api_request(
                                API_BASE_URL,
                                "PATCH",
                                f"/api/v1/agents/{active_agent['id']}",
                                json={
                                    "system_prompt": ed_prompt.strip(),
                                    "knowledge_base_ids": ed_kbs,
                                    "llm_provider": (
                                        None
                                        if ed_provider == "inherit"
                                        else ed_provider
                                    ),
                                    "llm_model": ed_model.strip() or None,
                                    "temperature": ed_temp,
                                    "use_knowledge_base": ed_use_kb,
                                },
                            )
                            if updated:
                                st.success("Agent updated.")
                                st.rerun()

                if st.button("🗑️ Delete Active Agent", use_container_width=True):
                    if api_request(
                        API_BASE_URL,
                        "DELETE",
                        f"/api/v1/agents/{active_agent['id']}",
                    ):
                        st.session_state.selected_agent_id = None
                        _reset_chat_state()
                        st.rerun()

                st.divider()
                st.header("⚙️ Chat Settings")
                attached_kbs = active_agent.get("knowledge_base_ids", [])
                if len(attached_kbs) > 1:
                    scope_opts = [None] + attached_kbs
                    agent_scope_kb_id = st.selectbox(
                        "Scope Chat to Knowledge Base",
                        options=scope_opts,
                        format_func=lambda k: (
                            "All attached KBs"
                            if k is None
                            else kb_name_by_id.get(k, k)
                        ),
                    )
                temperature = st.slider(
                    "Temperature",
                    0.0,
                    2.0,
                    float(active_agent.get("temperature", 0.7)),
                    0.1,
                )
                use_kb = st.toggle(
                    "Use Knowledge Base (RAG)",
                    value=bool(active_agent.get("use_knowledge_base", True)),
                )
                stream_mode = st.toggle("Stream Responses", value=True)

                render_conversation_picker(
                    API_BASE_URL,
                    f"/api/v1/agents/{active_agent['id']}/conversations",
                )
        else:
            st.info("Create an agent above and attach one or more knowledge bases.")


# ------------------------------------------------------------------
# Main Chat Area
# ------------------------------------------------------------------
st.title("📚 Document Intelligence")

if st.session_state.chat_mode == "Knowledge Base":
    if not active_kb:
        st.info(
            "Create or select a Knowledge Base in the sidebar, upload documents, and start chatting."
        )
        st.stop()

    st.caption(
        f"**Knowledge Base:** {active_kb['name']} · "
        f"LLM: `{active_kb.get('llm_provider', 'openai')}/{active_kb['llm_model']}` · "
        f"Embeddings: `{active_kb.get('embedding_provider', 'openai')}/{active_kb['embedding_model']}` · "
        f"Documents: `{len(docs_in_kb)}`"
    )
    if active_kb.get("description"):
        st.markdown(active_kb["description"])

    chat_path = f"/api/v1/knowledge-bases/{active_kb['id']}/chat"
    input_placeholder = f"Ask anything about '{active_kb['name']}'..."
else:
    if not active_agent:
        st.info(
            "Create or select an Agent in the sidebar, attach Knowledge Base(s), and start chatting."
        )
        st.stop()

    kb_names = [
        kb_name_by_id.get(kid, kid)
        for kid in active_agent.get("knowledge_base_ids", [])
    ]
    st.caption(
        f"**Agent:** {active_agent['name']} · "
        f"LLM: `{active_agent.get('llm_provider') or 'inherit'}/{active_agent.get('llm_model') or 'default'}` · "
        f"Knowledge Bases: `{', '.join(kb_names) if kb_names else 'None'}`"
    )
    if active_agent.get("description"):
        st.markdown(active_agent["description"])
    with st.expander("🧠 Agent System Prompt", expanded=False):
        st.code(active_agent["system_prompt"], language="markdown")

    chat_path = f"/api/v1/agents/{active_agent['id']}/chat"
    input_placeholder = f"Chat with '{active_agent['name']}'..."

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []), expanded=False)
            render_usage(msg.get("usage"))

if prompt := st.chat_input(input_placeholder):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload_messages = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.conversation_history
    ] + [{"role": "user", "content": prompt}]

    payload: Dict[str, Any] = {
        "messages": payload_messages,
        "conversation_id": st.session_state.conversation_id,
        "use_knowledge_base": use_kb,
        "temperature": temperature,
        "stream": stream_mode,
    }
    if st.session_state.chat_mode == "Knowledge Base" and selected_doc_ids:
        payload["filters"] = {"document_ids": selected_doc_ids}
    if st.session_state.chat_mode == "Agent" and agent_scope_kb_id:
        payload["knowledge_base_id"] = agent_scope_kb_id

    with st.chat_message("assistant"):
        if stream_mode:
            try:
                answer = st.write_stream(
                    stream_chat_events(API_BASE_URL, chat_path, payload)
                )
                meta = st.session_state.get("_last_stream_meta", {})
                st.session_state.conversation_id = meta.get(
                    "conversation_id", st.session_state.conversation_id
                )
                sources = meta.get("sources") or []
                usage = meta.get("usage")
                render_sources(sources, expanded=True)
                render_usage(usage)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "usage": usage,
                    }
                )
                st.session_state.conversation_history.extend(
                    [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer},
                    ]
                )
            except Exception as exc:
                logger.error("Streaming error (%s): %s", chat_path, exc, exc_info=True)
                st.error(f"Streaming error: {exc}")
        else:
            with st.spinner("Thinking..."):
                resp = api_request(
                    API_BASE_URL,
                    "POST",
                    chat_path,
                    json=payload,
                    timeout=90,
                )
            if resp:
                st.session_state.conversation_id = resp["conversation_id"]
                answer = resp["message"]["content"]
                sources = resp.get("sources", [])
                usage = resp.get("usage")
                st.markdown(answer)
                render_sources(sources, expanded=True)
                render_usage(usage)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "usage": usage,
                    }
                )
                st.session_state.conversation_history.extend(
                    [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer},
                    ]
                )
