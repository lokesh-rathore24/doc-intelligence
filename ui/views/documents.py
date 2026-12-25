"""Documents & Ingestion Manager workspace view."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from ui.api import SUPPORTED_UPLOAD_EXTENSIONS, api_request
from ui.components import (
    centered_columns,
    icon_kwargs,
    request_delete_confirmation,
    set_flash_toast,
    stretch_kwargs,
)
from ui.styles import (
    escape_html,
    format_bytes,
    format_timestamp,
    parse_json_object,
    pill_html,
    render_banner,
    render_empty_state,
    render_metric_row,
    status_variant,
)


def _upload_files_to_kb(
    base_url: str,
    kb_id: str,
    files_payload: List[Any],
    *,
    chunking_strategy: str,
    metadata_text: str,
    async_process: bool,
    deduplicate: bool,
    ocr_strategy: str = "none",
    vision_extraction: bool = False,
) -> bool:
    parsed_meta, meta_err = parse_json_object(metadata_text)
    if meta_err:
        st.error(f"Metadata JSON error: {meta_err}")
        return False

    form_data: Dict[str, str] = {}
    if chunking_strategy != "KB default":
        form_data["chunking_strategy"] = chunking_strategy
    if parsed_meta is not None:
        form_data["metadata"] = json.dumps(parsed_meta)
    if ocr_strategy != "none":
        form_data["ocr_strategy"] = ocr_strategy
    if vision_extraction:
        form_data["vision_extraction"] = "true"

    with st.spinner(f"Ingesting {len(files_payload)} document(s)..."):
        res = api_request(
            base_url,
            "POST",
            f"/api/v1/knowledge-bases/{kb_id}/documents",
            files=files_payload,
            data=form_data or None,
            params={
                "async_process": str(async_process).lower(),
                "deduplicate": str(deduplicate).lower(),
            },
            timeout=180,
        )

    if not res:
        return False

    docs = res.get("documents", [])
    deduped = sum(1 for d in docs if d.get("deduplicated"))
    pending = sum(1 for d in docs if d.get("status") in ("pending", "processing"))
    failed = [d for d in docs if d.get("status") == "failed"]

    summary_parts = [f"Processed {res.get('uploaded', len(docs))} file(s)"]
    if deduped:
        summary_parts.append(f"{deduped} deduplicated")
    if pending:
        summary_parts.append(f"{pending} queued in background")
    if failed:
        summary_parts.append(f"{len(failed)} failed")

    set_flash_toast(" · ".join(summary_parts), icon=":material/check_circle:")
    return True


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
    nav_cols = st.columns([1, 1, 3])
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

    # Ingestion Panel
    with st.container(border=True):
        st.subheader("Ingest Knowledge")
        tab_upload, tab_paste = st.tabs(["Upload Files", "Paste Text / Note"])

        with tab_upload:
            uploads = st.file_uploader(
                "Drop files or click to browse",
                type=list(SUPPORTED_UPLOAD_EXTENSIONS),
                accept_multiple_files=True,
                key=f"doc_uploader_{active_kb['id']}",
            )
            st.caption(
                "Supported formats: "
                + ", ".join(f"`.{ext}`" for ext in SUPPORTED_UPLOAD_EXTENSIONS)
            )

            with st.expander("Ingestion Options", expanded=False):
                opt1, opt2, opt3 = st.columns(3)
                up_chunking = opt1.selectbox(
                    "Chunking Strategy",
                    options=["KB default", "recursive", "llm"],
                    key="upload_chunking_opt",
                )
                up_dedup = opt2.toggle(
                    "Deduplicate (SHA-256)",
                    value=True,
                    key="upload_dedup_opt",
                )
                up_async = opt3.toggle(
                    "Async background job",
                    value=False,
                    key="upload_async_opt",
                )
                up_meta = st.text_input(
                    "Custom Metadata JSON (optional)",
                    placeholder='{"team": "platform", "source": "handbook"}',
                    key="upload_meta_opt",
                )
                o1, o2 = st.columns(2)
                up_ocr = o1.selectbox(
                    "OCR Strategy (PDF/Image)",
                    options=["none", "auto", "always"],
                    index=0,
                    key="upload_ocr_opt",
                )
                up_vision = o2.toggle(
                    "Vision LLM fallback",
                    value=False,
                    key="upload_vision_opt",
                )

            if st.button(
                f"Upload & Index{f' ({len(uploads)})' if uploads else ''}",
                type="primary",
                disabled=not bool(uploads),
                key="upload_submit_btn",
                **icon_kwargs(st.button, ":material/cloud_upload:"),
            ):
                files_payload = [
                    (
                        "files",
                        (f.name, f.getvalue(), f.type or "application/octet-stream"),
                    )
                    for f in uploads
                ]
                if _upload_files_to_kb(
                    base_url,
                    active_kb["id"],
                    files_payload,
                    chunking_strategy=up_chunking,
                    metadata_text=up_meta,
                    async_process=up_async,
                    deduplicate=up_dedup,
                    ocr_strategy=up_ocr,
                    vision_extraction=up_vision,
                ):
                    st.rerun()

        with tab_paste:
            paste_nonce = st.session_state.get("_paste_form_nonce", 0)
            with st.form(f"paste_text_form_{paste_nonce}", clear_on_submit=False):
                paste_title = st.text_input(
                    "Document Filename / Title",
                    placeholder="e.g. architecture-notes.md or release-policy.txt",
                )
                paste_body = st.text_area(
                    "Document Content",
                    placeholder="Paste plain text, Markdown, JSON, YAML, or meeting notes...",
                    height=180,
                )
                p1, p2, p3 = st.columns(3)
                paste_chunking = p1.selectbox(
                    "Chunking",
                    options=["KB default", "recursive", "llm"],
                )
                paste_dedup = p2.checkbox("Deduplicate", value=True)
                paste_meta = p3.text_input(
                    "Metadata JSON", placeholder='{"origin": "manual"}'
                )
                if st.form_submit_button(
                    "Save & Index Note",
                    type="primary",
                    **icon_kwargs(st.form_submit_button, ":material/note_add:"),
                ):
                    if not paste_body.strip():
                        st.warning("Document content cannot be empty.")
                    else:
                        fname = (paste_title or "note.txt").strip()
                        if not Path(fname).suffix:
                            fname = f"{fname}.txt"
                        payload = [
                            ("files", (fname, paste_body.encode("utf-8"), "text/plain"))
                        ]
                        if _upload_files_to_kb(
                            base_url,
                            active_kb["id"],
                            payload,
                            chunking_strategy=paste_chunking,
                            metadata_text=paste_meta,
                            async_process=False,
                            deduplicate=paste_dedup,
                        ):
                            st.session_state._paste_form_nonce = paste_nonce + 1
                            st.rerun()

    # Document Library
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

    if failed_count and status_filter == "All":
        st.warning(f"{failed_count} document(s) failed indexing. Expand details below to inspect error messages.")

    if not filtered_docs:
        st.info("No documents match the current filter.")
        return

    del_icon = icon_kwargs(st.button, ":material/delete_outline:")
    del_label = "Delete" if not del_icon else ""

    for doc in filtered_docs:
        doc_id = doc["id"]
        fname = doc["filename"]
        ext = Path(fname).suffix.lstrip(".").upper() or "FILE"
        status = doc.get("status", "unknown")
        chunks = doc.get("chunk_count", 0)
        size_str = format_bytes(doc.get("file_size"))
        uploaded_str = format_timestamp(doc.get("uploaded_at"))

        with st.container(border=True):
            c_info, c_action = centered_columns([6, 1])
            with c_info:
                badges = [
                    pill_html(status.upper(), status_variant(status)),
                    pill_html(ext, "indigo"),
                    pill_html(f"{chunks} chunks", "slate"),
                    pill_html(size_str, "slate"),
                    pill_html(f"Uploaded {uploaded_str}", "slate"),
                ]
                if doc.get("deduplicated"):
                    badges.append(pill_html("Deduplicated", "amber"))
                st.markdown(
                    f'<div class="di-card-title">{escape_html(fname)}</div>'
                    f'<div class="di-pills">{"".join(badges)}</div>',
                    unsafe_allow_html=True,
                )
                if doc.get("error_message"):
                    st.error(f"Error: {doc['error_message']}")

                meta = doc.get("metadata") or {}
                with st.expander("Document Details & Metadata", expanded=False):
                    d_cols = st.columns(3)
                    d_cols[0].caption(f"**ID:** `{doc_id}`")
                    d_cols[1].caption(f"**MIME:** `{doc.get('content_type') or 'unknown'}`")
                    short_hash = (doc.get("content_hash") or "")[:12] or "—"
                    d_cols[2].caption(f"**SHA-256:** `{short_hash}`")
                    if meta:
                        st.json(meta)

            with c_action:
                if st.button(
                    del_label,
                    key=f"doc_del_btn_{doc_id}",
                    help=f"Delete {fname}",
                    **del_icon,
                    **stretch_kwargs(st.button),
                ):
                    request_delete_confirmation(
                        base_url,
                        "document",
                        doc_id,
                        fname,
                        kb_id=active_kb["id"],
                    )
