"""Documents & Ingestion Manager workspace view."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from ui.api import api_request
from ui.components import (
    centered_columns,
    icon_kwargs,
    set_flash_toast,
    stretch_kwargs,
)
from ui.styles import (
    format_bytes,
    render_banner,
    render_empty_state,
    render_metric_row,
)
from ui.views.document_actions import (
    render_document_card,
    render_ingestion_panel,
    upload_files_to_kb,
)

__all__ = ["render_documents_view", "upload_files_to_kb"]


def render_documents_view(
    base_url: str,
    *,
    knowledge_bases: List[Dict[str, Any]],
    active_kb: Optional[Dict[str, Any]],
    docs_in_kb: List[Dict[str, Any]],
) -> None:
    """Render the Documents & Ingestion Manager view."""
    if not knowledge_bases or not active_kb:
        render_empty_state(
            "Select or Create a Knowledge Base",
            "Documents belong to isolated Knowledge Bases. Create one first to begin uploading files.",
        )
        _, c2, _ = st.columns([1, 2, 1])
        if c2.button(
            "Go to Knowledge Bases",
            type="primary",
            **icon_kwargs(st.button, ":material/library_books:"),
            **stretch_kwargs(st.button),
        ):
            st.session_state.active_view = "Knowledge Bases"
            st.rerun()
        return

    render_banner(
        f"Documents · {active_kb['name']}",
        subtitle="Upload multi-format files, paste notes, monitor indexing status, and manage your document library.",
        pills=[
            (f"Chunking: {active_kb.get('chunking_strategy', 'recursive')}", "indigo"),
            (f"Chunk Size: {active_kb.get('chunk_size', 2000)}", "slate"),
            (
                f"Embeddings: {active_kb.get('embedding_provider', 'openai')}/{active_kb.get('embedding_model', '')}",
                "slate",
            ),
        ],
    )

    ready_count = sum(1 for d in docs_in_kb if d.get("status") == "ready")
    processing_count = sum(
        1 for d in docs_in_kb if d.get("status") in ("pending", "processing")
    )
    failed_count = sum(1 for d in docs_in_kb if d.get("status") == "failed")
    total_chunks = sum(int(d.get("chunk_count") or 0) for d in docs_in_kb)
    total_bytes = sum(int(d.get("file_size") or 0) for d in docs_in_kb)

    render_metric_row(
        [
            ("Total Documents", len(docs_in_kb)),
            ("Ready", ready_count),
            ("Total Chunks", f"{total_chunks:,}"),
            ("Storage Size", format_bytes(total_bytes)),
        ]
    )

    st.write("")
    nav_cols = st.columns([1.15, 1.25, 1.15, 2.45])
    if nav_cols[0].button(
        "Chat with KB",
        key="docs_to_chat_btn",
        **icon_kwargs(st.button, ":material/chat:"),
        **stretch_kwargs(st.button),
    ):
        st.session_state.chat_mode = "Knowledge Base"
        st.session_state.active_view = "Chat"
        st.rerun()
    if nav_cols[1].button(
        "Semantic Search",
        key="docs_to_search_btn",
        **icon_kwargs(st.button, ":material/search:"),
        **stretch_kwargs(st.button),
    ):
        st.session_state.active_view = "Search"
        st.rerun()
    if docs_in_kb and nav_cols[2].button(
        "Reindex KB",
        key="docs_reindex_kb_btn",
        help="Re-chunk and re-embed all ready documents in this KB",
        **icon_kwargs(st.button, ":material/sync:"),
        **stretch_kwargs(st.button),
    ):
        with st.spinner("Reindexing Knowledge Base..."):
            reindexed = api_request(
                base_url,
                "POST",
                f"/api/v1/knowledge-bases/{active_kb['id']}/reindex",
                timeout=180,
            )
        if reindexed is not None:
            set_flash_toast(
                f"Reindexed {reindexed.get('total', 0)} document(s)",
                icon=":material/sync:",
            )
            st.rerun()

    if processing_count:
        p1, p2 = centered_columns([4, 1.3])
        p1.info(
            f"{processing_count} document(s) are currently pending or processing in the background."
        )
        if p2.button(
            "Refresh Status",
            key="refresh_async_docs_btn",
            **icon_kwargs(st.button, ":material/refresh:"),
            **stretch_kwargs(st.button),
        ):
            st.rerun()

    render_ingestion_panel(base_url, active_kb)

    st.subheader(f"Document Library ({len(docs_in_kb)})")
    if not docs_in_kb:
        render_empty_state(
            "No Documents Indexed Yet",
            "Upload documents or paste text above to build this knowledge base's vector index.",
        )
        return

    f1, f2 = st.columns([3, 1.5])
    query_filter = f1.text_input(
        "Filter documents",
        placeholder="Search by filename...",
        label_visibility="collapsed",
        key="doc_lib_search",
    )
    status_filter = f2.selectbox(
        "Status",
        options=["All", "ready", "pending", "processing", "failed"],
        label_visibility="collapsed",
        key="doc_lib_status_filter",
    )

    filtered_docs = [
        d
        for d in docs_in_kb
        if (not query_filter or query_filter.lower() in d["filename"].lower())
        and (status_filter == "All" or d.get("status") == status_filter)
    ]

    if failed_count and status_filter in ("All", "failed"):
        f_warn, f_btn = centered_columns([4, 1.3])
        f_warn.warning(
            f"{failed_count} document(s) failed indexing. Retry individual files below or retry all failed jobs."
        )
        if f_btn.button(
            "Retry Failed",
            key="retry_failed_docs_btn",
            **icon_kwargs(st.button, ":material/replay:"),
            **stretch_kwargs(st.button),
        ):
            with st.spinner("Retrying failed documents..."):
                retried = api_request(
                    base_url,
                    "POST",
                    f"/api/v1/knowledge-bases/{active_kb['id']}/documents/retry-failed",
                    timeout=180,
                )
            if retried is not None:
                recovered = int(retried.get("total", 0))
                still_failed = max(0, failed_count - recovered)
                msg = f"Retried {recovered} document(s)"
                if still_failed:
                    msg += f" · {still_failed} still failed"
                set_flash_toast(msg, icon=":material/replay:")
                st.rerun()

    if not filtered_docs:
        st.info("No documents match the current filter.")
        return

    del_icon = icon_kwargs(st.button, ":material/delete_outline:")
    del_label = "Delete" if not del_icon else ""
    for doc in filtered_docs:
        render_document_card(
            base_url,
            active_kb["id"],
            doc,
            del_icon=del_icon,
            del_label=del_label,
        )
