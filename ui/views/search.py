"""Semantic Search Playground workspace view."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from ui.api import api_request
from ui.components import icon_kwargs, stretch_kwargs
from ui.styles import (
    escape_html,
    parse_json_object,
    pill_html,
    render_banner,
    render_empty_state,
    render_metric_row,
    score_variant,
)


def render_search_view(
    base_url: str,
    *,
    knowledge_bases: List[Dict[str, Any]],
    active_kb: Optional[Dict[str, Any]],
    docs_in_kb: List[Dict[str, Any]],
) -> None:
    """Render the Semantic Search Playground view."""
    if not knowledge_bases or not active_kb:
        render_empty_state(
            "Select or Create a Knowledge Base",
            "Choose a Knowledge Base in the sidebar to inspect vector search retrieval and similarity scores.",
        )
        c1, c2, c3 = st.columns([1, 2, 1])
        if c2.button(
            "Go to Knowledge Bases",
            type="primary",
            **icon_kwargs(st.button, ":material/library_books:"),
            **stretch_kwargs(st.button),
        ):
            st.session_state.active_view = "Knowledge Bases"
            st.rerun()
        return

    if st.session_state.get("search_kb_id") != active_kb["id"]:
        st.session_state.search_results = None
        st.session_state.search_kb_id = active_kb["id"]

    ready_count = sum(1 for d in docs_in_kb if d.get("status") == "ready")
    render_banner(
        f"Semantic Search · {active_kb['name']}",
        subtitle="Inspect raw vector retrieval, test similarity thresholds, and verify metadata filters before chatting.",
        pills=[
            (f"{ready_count}/{len(docs_in_kb)} docs ready", "emerald" if ready_count else "amber"),
            (
                f"Embeddings: {active_kb.get('embedding_provider', 'openai')}/{active_kb.get('embedding_model', '')}",
                "slate",
            ),
        ],
    )

    if not docs_in_kb:
        render_empty_state(
            "No Documents to Search",
            "Upload documents into this Knowledge Base first before running vector similarity search.",
        )
        c1, c2, c3 = st.columns([1, 2, 1])
        if c2.button(
            "Upload Documents",
            type="primary",
            **icon_kwargs(st.button, ":material/upload_file:"),
            **stretch_kwargs(st.button),
        ):
            st.session_state.active_view = "Documents"
            st.rerun()
        return

    doc_map = {d["id"]: d["filename"] for d in docs_in_kb}

    with st.form("semantic_search_form"):
        q_col, btn_col = st.columns([4.5, 1.2])
        query = q_col.text_input(
            "Search Query",
            placeholder="Ask a question or enter keywords to match semantically...",
            label_visibility="collapsed",
        )
        submitted = btn_col.form_submit_button(
            "Search",
            type="primary",
            **icon_kwargs(st.form_submit_button, ":material/search:"),
            **stretch_kwargs(st.form_submit_button),
        )

        c1, c2, c3, c4 = st.columns(4)
        limit = c1.slider("Max Results (limit)", 1, 50, 10)
        min_score = c2.slider("Min Similarity Score", 0.0, 1.0, 0.30, 0.05)
        max_per_doc = c3.number_input(
            "Max Chunks / Doc (0 = unlimited)", min_value=0, max_value=20, value=3
        )
        search_mode = c4.selectbox(
            "Search Mode", options=["hybrid", "vector", "keyword"], index=0
        )

        with st.expander("Filters & Reranking (Optional)", expanded=False):
            r1, r2 = st.columns(2)
            rerank_hits = r1.toggle("Rerank Results", value=False)
            expand_neighbors = r2.slider("Neighbor Context Window", 0, 3, 0, 1)
            f1, f2 = st.columns(2)
            selected_docs = f1.multiselect(
                "Filter to Specific Document(s)",
                options=list(doc_map.keys()),
                format_func=lambda did: doc_map.get(did, did),
            )
            file_type = f2.text_input(
                "File Extension (without dot)",
                placeholder="e.g. pdf, md, json",
            )
            custom_filters_raw = st.text_input(
                "Custom Chunk Metadata Filters (JSON)",
                placeholder='e.g. {"team": "platform"}',
            )

    if submitted:
        if not query.strip():
            st.warning("Enter a search query.")
        else:
            parsed_custom, err = parse_json_object(custom_filters_raw)
            if err:
                st.error(f"Filter JSON error: {err}")
            else:
                filters: Dict[str, Any] = {}
                if parsed_custom:
                    filters.update(parsed_custom)
                if selected_docs:
                    filters["document_ids"] = selected_docs
                if file_type.strip():
                    filters["file_type"] = file_type.strip().lstrip(".").lower()

                payload: Dict[str, Any] = {
                    "query": query.strip(),
                    "limit": int(limit),
                    "min_score": float(min_score),
                    "max_per_document": int(max_per_doc) if max_per_doc > 0 else None,
                    "search_mode": search_mode,
                    "rerank": bool(rerank_hits),
                    "expand_neighbors": int(expand_neighbors),
                    "filters": filters or None,
                }
                with st.spinner("Searching vector index..."):
                    resp = api_request(
                        base_url,
                        "POST",
                        f"/api/v1/knowledge-bases/{active_kb['id']}/search",
                        json=payload,
                    )
                if resp is not None:
                    st.session_state.search_results = resp
                    st.session_state.search_kb_id = active_kb["id"]

    results_data = st.session_state.get("search_results")
    if not results_data:
        return

    chunks = results_data.get("results", [])
    total_found = results_data.get("total_found", len(chunks))

    if total_found == 0:
        render_empty_state(
            "No Matching Passages Found",
            "Try lowering the Minimum Similarity Score slider, rephrasing your query, or clearing document filters.",
        )
        return

    scores = [
        float(c["similarity_score"])
        for c in chunks
        if isinstance(c.get("similarity_score"), (int, float))
    ]
    top_score = f"{max(scores):.3f}" if scores else "—"
    avg_score = f"{(sum(scores) / len(scores)):.3f}" if scores else "—"
    unique_docs = len(
        {
            (c.get("metadata") or {}).get("document_id")
            or (c.get("metadata") or {}).get("document_filename")
            for c in chunks
        }
    )

    render_metric_row(
        [
            ("Matched Chunks", total_found),
            ("Unique Docs", unique_docs),
            ("Top Score", top_score),
            ("Avg Score", avg_score),
        ]
    )
    st.write("")

    for idx, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata") or {}
        fname = meta.get("document_filename") or "Unknown document"
        cidx = meta.get("chunk_index", "N/A")
        score = chunk.get("similarity_score")
        score_label = f"{score:.3f}" if isinstance(score, (int, float)) else "N/A"
        variant = score_variant(score)

        with st.container(border=True):
            h1, h2 = st.columns([4, 1.4])
            page_num = meta.get("page_number")
            section_path = meta.get("section_path")
            extra_pills = ""
            if page_num is not None:
                extra_pills += f" {pill_html(f'p. {page_num}', 'slate')}"
            if section_path:
                extra_pills += f" {pill_html(str(section_path), 'slate')}"
            h1.markdown(
                f"**#{idx} · {escape_html(fname)}** &nbsp; "
                f"{pill_html(f'Chunk #{cidx}', 'slate')}{extra_pills}",
                unsafe_allow_html=True,
            )
            h2.markdown(
                f'<div style="text-align:right;">{pill_html(f"Score {score_label}", variant)}</div>',
                unsafe_allow_html=True,
            )
            if isinstance(score, (int, float)):
                st.progress(min(max(float(score), 0.0), 1.0))

            st.markdown(
                f'<div class="di-citation-text">{escape_html(chunk.get("text", ""))}</div>',
                unsafe_allow_html=True,
            )

            extra_meta = {
                k: v
                for k, v in meta.items()
                if k
                not in (
                    "document_id",
                    "document_filename",
                    "knowledge_base_id",
                    "chunk_index",
                )
            }
            with st.expander("Chunk Metadata", expanded=False):
                st.caption(
                    f"`chunk_id`: `{chunk.get('chunk_id')}` · "
                    f"`document_id`: `{meta.get('document_id')}`"
                )
                if extra_meta:
                    st.json(extra_meta)
