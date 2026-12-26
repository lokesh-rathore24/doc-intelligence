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
    ocr_strategy: str = "auto",
    vision_extraction: bool = False,
    auto_enrich: bool = False,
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
    if ocr_strategy in ("auto", "always", "never"):
        form_data["ocr_strategy"] = ocr_strategy
    if vision_extraction:
        form_data["vision_extraction"] = "true"
    if auto_enrich:
        form_data["auto_enrich"] = "true"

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
                o1, o2, o3 = st.columns(3)
                up_ocr = o1.selectbox(
                    "OCR Strategy (PDF/Image)",
                    options=["auto", "always", "never"],
                    index=0,
                    key="upload_ocr_opt",
                )
                up_vision = o2.toggle(
                    "Vision LLM fallback",
                    value=False,
                    key="upload_vision_opt",
                )
                up_enrich = o3.toggle(
                    "Auto-enrich (AI summary & tags)",
                    value=False,
                    key="upload_enrich_opt",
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
                    auto_enrich=up_enrich,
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
        f_warn, f_btn = centered_columns([4, 1.3])
        f_warn.warning(
            f"{failed_count} document(s) failed indexing. Expand details below or retry failed jobs."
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
                set_flash_toast(
                    f"Retried {retried.get('total', 0)} failed document(s)",
                    icon=":material/replay:",
                )
                st.rerun()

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
                with st.expander("Document Details, AI Actions & Metadata", expanded=False):
                    d_cols = st.columns(3)
                    d_cols[0].caption(f"**ID:** `{doc_id}`")
                    d_cols[1].caption(f"**MIME:** `{doc.get('content_type') or 'unknown'}`")
                    short_hash = (doc.get("content_hash") or "")[:12] or "—"
                    d_cols[2].caption(f"**SHA-256:** `{short_hash}`")

                    ai_cols = st.columns(2)
                    if ai_cols[0].button(
                        "AI Summarize & Tag",
                        key=f"doc_sum_btn_{doc_id}",
                        **icon_kwargs(st.button, ":material/auto_awesome:"),
                        **stretch_kwargs(st.button),
                    ):
                        with st.spinner(f"Summarizing {fname}..."):
                            summary_res = api_request(
                                base_url,
                                "POST",
                                f"/api/v1/knowledge-bases/{active_kb['id']}/documents/{doc_id}/summarize",
                                timeout=90,
                            )
                        if summary_res:
                            summaries = dict(st.session_state.get("_doc_summaries") or {})
                            summaries[doc_id] = summary_res
                            st.session_state._doc_summaries = summaries

                    if ai_cols[1].button(
                        "Reprocess Document",
                        key=f"doc_reproc_btn_{doc_id}",
                        **icon_kwargs(st.button, ":material/refresh:"),
                        **stretch_kwargs(st.button),
                    ):
                        with st.spinner(f"Reprocessing {fname}..."):
                            reproc_res = api_request(
                                base_url,
                                "POST",
                                f"/api/v1/knowledge-bases/{active_kb['id']}/documents/{doc_id}/reprocess",
                                timeout=180,
                            )
                        if reproc_res:
                            set_flash_toast(
                                f"Reprocessed '{fname}'",
                                icon=":material/check_circle:",
                            )
                            st.rerun()

                    cached_summary = (st.session_state.get("_doc_summaries") or {}).get(
                        doc_id
                    )
                    if cached_summary:
                        st.info(cached_summary.get("summary") or "No summary returned.")
                        topics = cached_summary.get("key_topics") or []
                        topic_pills = " ".join(pill_html(t, "indigo") for t in topics)
                        meta_pills = (
                            f"{pill_html(cached_summary.get('document_type', 'unknown'), 'slate')} "
                            f"{pill_html(cached_summary.get('language', 'en'), 'slate')} "
                            f"{topic_pills}"
                        )
                        st.markdown(
                            f'<div class="di-pills">{meta_pills}</div>',
                            unsafe_allow_html=True,
                        )

                    with st.container(border=True):
                        st.markdown("**Extract Structured JSON**")
                        default_schema = json.dumps(
                            {
                                "type": "object",
                                "properties": {
                                    "title": {"type": "string"},
                                    "key_points": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                },
                            },
                            indent=2,
                        )
                        ext_schema_raw = st.text_area(
                            "Target JSON Schema",
                            value=default_schema,
                            height=110,
                            key=f"extract_schema_{doc_id}",
                        )
                        ext_instr = st.text_input(
                            "Instructions (optional)",
                            placeholder="e.g. Extract SLA targets and owners",
                            key=f"extract_instr_{doc_id}",
                        )
                        if st.button(
                            "Run Structured Extraction",
                            key=f"run_extract_btn_{doc_id}",
                            **icon_kwargs(st.button, ":material/data_object:"),
                        ):
                            parsed_schema, schema_err = parse_json_object(ext_schema_raw)
                            if schema_err or not parsed_schema:
                                st.error(schema_err or "Provide a valid JSON Schema object.")
                            else:
                                with st.spinner("Extracting structured fields..."):
                                    ext_res = api_request(
                                        base_url,
                                        "POST",
                                        "/api/v1/documents/extract",
                                        json={
                                            "document_id": doc_id,
                                            "knowledge_base_id": active_kb["id"],
                                            "json_schema": parsed_schema,
                                            "instructions": ext_instr.strip() or None,
                                        },
                                        timeout=120,
                                    )
                                if ext_res and "data" in ext_res:
                                    extracted_map = dict(
                                        st.session_state.get("_doc_extracted") or {}
                                    )
                                    extracted_map[doc_id] = ext_res["data"]
                                    st.session_state._doc_extracted = extracted_map

                        cached_ext = (st.session_state.get("_doc_extracted") or {}).get(
                            doc_id
                        )
                        if cached_ext is not None:
                            st.json(cached_ext)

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
