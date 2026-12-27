"""FastAPI REST endpoints for Knowledge Bases, Document Uploads, Search, and Chat."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Dict, List, Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse

from app.api.dependencies import get_doc_intelligence, verify_api_key
from app.api.models import (
    AgentChatRequest,
    AgentCreate,
    AgentInfo,
    AgentListResponse,
    AgentUpdate,
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationListResponse,
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentSummaryResponse,
    KnowledgeBaseCreate,
    KnowledgeBaseInfo,
    KnowledgeBaseListResponse,
    KnowledgeBaseUpdate,
    SearchRequest,
    SearchResponse,
    StructuredExtractRequest,
    UploadDocumentsResponse,
)
from doc_intelligence import (
    AsyncDocIntelligence,
    ConfigurationError,
    ConflictError,
    DocIntelligenceError,
    ExtractionError,
    NotFoundError,
    ProviderError,
    UnsupportedFileError,
    ValidationError,
)
from doc_intelligence.utils import UNSET

logger = logging.getLogger(__name__)
router = APIRouter(dependencies=[Depends(verify_api_key)])

_READ_CHUNK_BYTES = 1024 * 1024


def _raise_http_error(exc: Exception) -> None:
    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, NotFoundError):
        logger.debug("Resource not found: %s", exc)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, ConflictError):
        logger.debug("Conflict error: %s", exc)
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, UnsupportedFileError):
        logger.debug("Unsupported file error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)
        )
    if isinstance(exc, (ValidationError, ExtractionError, ValueError)):
        logger.debug("Validation/extraction error: %s", exc)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, ConfigurationError):
        logger.warning("Service configuration error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )
    if isinstance(exc, ProviderError):
        logger.warning("Upstream provider error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)
        )
    error_ref = uuid.uuid4().hex[:8]
    logger.error("Unhandled API error [ref=%s]: %s", error_ref, exc, exc_info=True)
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Internal server error (reference={error_ref})",
    )


async def _read_upload_bounded(
    upload: UploadFile, max_bytes: Optional[int]
) -> bytes:
    """Read an UploadFile incrementally while enforcing max_upload_bytes."""
    if max_bytes is None:
        return await upload.read()

    buf = bytearray()
    while True:
        chunk = await upload.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
                detail=(
                    f"Uploaded file '{upload.filename or 'file'}' exceeds "
                    f"maximum allowed size of {max_bytes} bytes"
                ),
            )
    return bytes(buf)


# ------------------------------------------------------------------
# Knowledge Bases
# ------------------------------------------------------------------


@router.post(
    "/knowledge-bases",
    response_model=KnowledgeBaseInfo,
    status_code=status.HTTP_201_CREATED,
)
async def create_knowledge_base(
    payload: KnowledgeBaseCreate,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Create a new isolated knowledge base."""
    try:
        kb = await client.create_knowledge_base(
            payload.name,
            description=payload.description,
            system_prompt=payload.system_prompt,
            embedding_provider=payload.embedding_provider,
            embedding_model=payload.embedding_model,
            llm_provider=payload.llm_provider,
            llm_model=payload.llm_model,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            min_chunk_size=payload.min_chunk_size,
            chunking_strategy=payload.chunking_strategy,
            metadata=payload.metadata,
        )
        logger.info("API created knowledge base id=%s name=%s", kb.id, kb.name)
        return kb
    except Exception as exc:
        _raise_http_error(exc)


@router.get("/knowledge-bases", response_model=KnowledgeBaseListResponse)
async def list_knowledge_bases(
    limit: Optional[int] = Query(None, gt=0, le=500),
    offset: int = Query(0, ge=0),
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """List knowledge bases."""
    try:
        kbs = await client.list_knowledge_bases(limit=limit, offset=offset)
        return KnowledgeBaseListResponse(total=len(kbs), knowledge_bases=kbs)
    except Exception as exc:
        _raise_http_error(exc)


@router.get("/knowledge-bases/{kb_id}", response_model=KnowledgeBaseInfo)
async def get_knowledge_base(
    kb_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Retrieve a knowledge base by ID."""
    try:
        return await client.get_knowledge_base(kb_id)
    except Exception as exc:
        _raise_http_error(exc)


@router.patch("/knowledge-bases/{kb_id}", response_model=KnowledgeBaseInfo)
async def update_knowledge_base(
    kb_id: str,
    payload: KnowledgeBaseUpdate,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Update knowledge base configuration."""
    try:
        fields_set = getattr(payload, "model_fields_set", set())
        return await client.update_knowledge_base(
            kb_id,
            name=payload.name,
            description=(
                payload.description if "description" in fields_set else UNSET
            ),
            system_prompt=(
                payload.system_prompt if "system_prompt" in fields_set else UNSET
            ),
            llm_provider=(
                payload.llm_provider if "llm_provider" in fields_set else UNSET
            ),
            llm_model=payload.llm_model if "llm_model" in fields_set else UNSET,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            min_chunk_size=payload.min_chunk_size,
            chunking_strategy=payload.chunking_strategy,
            metadata=payload.metadata,
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.delete("/knowledge-bases/{kb_id}", response_model=DeleteResponse)
async def delete_knowledge_base(
    kb_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Delete a knowledge base and all its documents, vectors, and conversations."""
    try:
        await client.delete_knowledge_base(kb_id)
        logger.info("API deleted knowledge base id=%s", kb_id)
        return DeleteResponse(id=kb_id, resource="knowledge_base")
    except Exception as exc:
        _raise_http_error(exc)


# ------------------------------------------------------------------
# Document Upload & Management
# ------------------------------------------------------------------


async def _run_background_ingestion(
    client: AsyncDocIntelligence,
    kb_id: str,
    doc_id: str,
    data: Optional[bytes],
    chunking_strategy: Optional[str],
    metadata: Optional[Dict[str, Any]],
    ocr_strategy: Optional[str] = None,
    vision_extraction: Optional[bool] = None,
    auto_enrich: bool = False,
) -> None:
    try:
        await client.process_pending_document(
            kb_id,
            doc_id,
            data,
            chunking_strategy=chunking_strategy,
            extra_metadata=metadata,
            ocr_strategy=ocr_strategy,
            vision_extraction=vision_extraction,
            auto_enrich=auto_enrich,
        )
    except Exception as exc:
        logger.error("Background ingestion failed for doc %s: %s", doc_id, exc)


@router.post(
    "/knowledge-bases/{kb_id}/documents",
    response_model=UploadDocumentsResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_documents(
    kb_id: str,
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    metadata: Optional[str] = Form(None),
    chunking_strategy: Optional[str] = Form(None),
    ocr_strategy: Optional[str] = Form(None),
    vision_extraction: Optional[bool] = Form(None),
    auto_enrich: bool = Form(False),
    async_process: bool = Query(
        False,
        description="Process chunking and embeddings in the background and return pending status immediately.",
    ),
    deduplicate: bool = Query(True),
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Upload one or more documents to a knowledge base."""
    try:
        parsed_meta: Optional[Dict[str, Any]] = None
        if metadata:
            try:
                parsed_meta = json.loads(metadata)
                if not isinstance(parsed_meta, dict):
                    raise ValueError("metadata must be a JSON object")
            except json.JSONDecodeError as exc:
                raise ValidationError(f"Invalid metadata JSON: {exc}")

        if not files:
            raise ValidationError("At least one file must be uploaded")
        if chunking_strategy is not None and chunking_strategy not in (
            "recursive",
            "llm",
        ):
            raise ValidationError("chunking_strategy must be 'recursive' or 'llm'")
        if ocr_strategy is not None and ocr_strategy not in ("auto", "always", "never"):
            raise ValidationError(
                "ocr_strategy must be 'auto', 'always', or 'never'"
            )
        await client.get_knowledge_base(kb_id)

        logger.info(
            "API uploading %d document(s) to kb_id=%s async_process=%s",
            len(files),
            kb_id,
            async_process,
        )
        uploaded_docs: List[DocumentInfo] = []
        created_pending_ids: List[str] = []
        pending_tasks: List[tuple] = []
        try:
            for idx, upload in enumerate(files):
                filename = upload.filename or "document.txt"
                try:
                    raw_bytes = await _read_upload_bounded(
                        upload, client.config.max_upload_bytes
                    )
                finally:
                    await upload.close()

                if async_process:
                    doc_info, raw_data, should_process = (
                        await client.schedule_document_upload(
                            kb_id,
                            raw_bytes,
                            filename=filename,
                            metadata=parsed_meta,
                            deduplicate=deduplicate,
                        )
                    )
                    del raw_bytes
                    if should_process:
                        created_pending_ids.append(doc_info.id)
                        pending_tasks.append((doc_info.id, raw_data))
                    uploaded_docs.append(doc_info)
                else:
                    doc_info = await client.upload_document(
                        kb_id,
                        raw_bytes,
                        filename=filename,
                        metadata=parsed_meta,
                        chunking_strategy=chunking_strategy,
                        deduplicate=deduplicate,
                        ocr_strategy=ocr_strategy,
                        vision_extraction=vision_extraction,
                        auto_enrich=auto_enrich,
                    )
                    del raw_bytes
                    uploaded_docs.append(doc_info)
        except Exception:
            for pending_id in created_pending_ids:
                try:
                    await client.delete_document(pending_id, kb_id=kb_id)
                except Exception:
                    pass
            raise
        finally:
            for upload in files:
                try:
                    await upload.close()
                except Exception:
                    pass

        for pending_id, raw_data in pending_tasks:
            background_tasks.add_task(
                _run_background_ingestion,
                client,
                kb_id,
                pending_id,
                raw_data,
                chunking_strategy,
                parsed_meta,
                ocr_strategy,
                vision_extraction,
                auto_enrich,
            )

        return UploadDocumentsResponse(
            knowledge_base_id=kb_id,
            uploaded=len(uploaded_docs),
            documents=uploaded_docs,
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.get(
    "/knowledge-bases/{kb_id}/documents",
    response_model=DocumentListResponse,
)
async def list_kb_documents(
    kb_id: str,
    status_filter: Optional[str] = Query(None, alias="status"),
    limit: Optional[int] = Query(None, gt=0, le=500),
    offset: int = Query(0, ge=0),
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """List documents inside a knowledge base."""
    try:
        docs = await client.list_documents(
            kb_id, status=status_filter, limit=limit, offset=offset
        )
        return DocumentListResponse(
            knowledge_base_id=kb_id, total=len(docs), documents=docs
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.get(
    "/knowledge-bases/{kb_id}/documents/{document_id}",
    response_model=DocumentInfo,
)
async def get_kb_document(
    kb_id: str,
    document_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Get details of a document inside a knowledge base."""
    try:
        return await client.get_document(document_id, kb_id=kb_id)
    except Exception as exc:
        _raise_http_error(exc)


@router.get("/documents/{document_id}", response_model=DocumentInfo)
async def get_document(
    document_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Get document details by ID (useful for polling async upload status)."""
    try:
        return await client.get_document(document_id)
    except Exception as exc:
        _raise_http_error(exc)


@router.delete(
    "/knowledge-bases/{kb_id}/documents/{document_id}",
    response_model=DeleteResponse,
)
async def delete_kb_document(
    kb_id: str,
    document_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Delete a document and its embeddings from a knowledge base."""
    try:
        await client.delete_document(document_id, kb_id=kb_id)
        logger.info("API deleted document id=%s kb_id=%s", document_id, kb_id)
        return DeleteResponse(id=document_id, resource="document")
    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/knowledge-bases/{kb_id}/reindex",
    response_model=DocumentListResponse,
)
async def reindex_kb(
    kb_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Re-chunk and re-embed all documents in a knowledge base."""
    try:
        docs = await client.reindex_knowledge_base(kb_id)
        return DocumentListResponse(
            knowledge_base_id=kb_id, total=len(docs), documents=docs
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/knowledge-bases/{kb_id}/documents/retry-failed",
    response_model=DocumentListResponse,
)
async def retry_failed_kb_documents(
    kb_id: str,
    chunking_strategy: Optional[str] = Query(None),
    ocr_strategy: Optional[str] = Query(None),
    vision_extraction: Optional[bool] = Query(None),
    auto_enrich: bool = Query(False),
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Retry indexing all failed documents in a knowledge base."""
    try:
        docs = await client.retry_failed_documents(
            kb_id,
            chunking_strategy=chunking_strategy,
            ocr_strategy=ocr_strategy,
            vision_extraction=vision_extraction,
            auto_enrich=auto_enrich,
        )
        return DocumentListResponse(
            knowledge_base_id=kb_id, total=len(docs), documents=docs
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/knowledge-bases/{kb_id}/documents/{document_id}/retry",
    response_model=DocumentInfo,
)
async def retry_kb_document(
    kb_id: str,
    document_id: str,
    chunking_strategy: Optional[str] = Query(None),
    ocr_strategy: Optional[str] = Query(None),
    vision_extraction: Optional[bool] = Query(None),
    auto_enrich: bool = Query(False),
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Retry indexing a single failed (or pending) document."""
    try:
        return await client.retry_document(
            document_id,
            kb_id=kb_id,
            chunking_strategy=chunking_strategy,
            ocr_strategy=ocr_strategy,
            vision_extraction=vision_extraction,
            auto_enrich=auto_enrich,
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/knowledge-bases/{kb_id}/documents/{document_id}/reprocess",
    response_model=DocumentInfo,
)
async def reprocess_kb_document(
    kb_id: str,
    document_id: str,
    chunking_strategy: Optional[str] = Query(None),
    ocr_strategy: Optional[str] = Query(None),
    vision_extraction: Optional[bool] = Query(None),
    auto_enrich: bool = Query(False),
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Re-extract, re-chunk, and re-embed a single document."""
    try:
        return await client.reprocess_document(
            document_id,
            kb_id=kb_id,
            chunking_strategy=chunking_strategy,
            ocr_strategy=ocr_strategy,
            vision_extraction=vision_extraction,
            auto_enrich=auto_enrich,
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/knowledge-bases/{kb_id}/documents/{document_id}/summarize",
    response_model=DocumentSummaryResponse,
)
async def summarize_kb_document(
    kb_id: str,
    document_id: str,
    llm_provider: Optional[str] = Query(None),
    llm_model: Optional[str] = Query(None),
    persist: bool = Query(True),
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Generate and optionally persist a summary and metadata tags for an indexed document."""
    try:
        return await client.summarize_document(
            document_id,
            kb_id=kb_id,
            llm_provider=llm_provider,
            llm_model=llm_model,
            persist=persist,
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.post("/documents/extract")
async def extract_structured_json(
    payload: StructuredExtractRequest,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Extract structured JSON matching a JSON schema from raw text or an indexed document."""
    try:
        if not payload.document_id and not (payload.text and payload.text.strip()):
            raise ValidationError("Either document_id or text is required")

        await client.initialize()
        eff_provider = payload.llm_provider
        eff_model = payload.llm_model
        text_val = payload.text

        if payload.document_id:
            doc, doc_text = await client._load_document_text(
                payload.document_id, kb_id=payload.knowledge_base_id
            )
            text_val = doc_text
            if eff_provider is None and eff_model is None:
                async with client.database.session() as session:
                    kb = await client.kb_repo.get(session, doc.knowledge_base_id)
                    if kb is not None:
                        eff_provider = kb.llm_provider
                        eff_model = kb.llm_model

        pname, mname = client.providers.resolve_llm(
            provider=eff_provider, model=eff_model
        )
        backend = client.providers.get(pname)
        data = await client.structured_extractor.extract_raw_schema(
            text=text_val or "",
            json_schema=payload.json_schema,
            provider=backend,
            model=mname,
            instructions=payload.instructions,
            temperature=payload.temperature,
        )
        return {"data": data}
    except Exception as exc:
        _raise_http_error(exc)


# ------------------------------------------------------------------
# Search & Chat
# ------------------------------------------------------------------


@router.post("/knowledge-bases/{kb_id}/search", response_model=SearchResponse)
async def search_knowledge_base(
    kb_id: str,
    request: SearchRequest,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Semantic vector search inside a specific knowledge base."""
    try:
        return await client.search(
            kb_id,
            request.query,
            limit=request.limit,
            min_score=request.min_score,
            filters=request.filters,
            max_per_document=request.max_per_document,
            search_mode=request.search_mode,
            rerank=request.rerank,
            expand_neighbors=request.expand_neighbors,
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.post("/search", response_model=SearchResponse)
async def search_alias(
    request: SearchRequest,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Convenience search endpoint accepting knowledge_base_id in request body."""
    if not request.knowledge_base_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="knowledge_base_id is required",
        )
    return await search_knowledge_base(request.knowledge_base_id, request, client)


def _sse_stream_response(async_iter_factory) -> StreamingResponse:
    async def event_generator():
        stream = None
        try:
            stream = async_iter_factory()
            async for chunk in stream:
                yield f"data: {chunk.model_dump_json()}\n\n"
        except DocIntelligenceError as exc:
            logger.warning("SSE streaming client/provider error: %s", exc)
            error_payload = json.dumps({"error": str(exc)})
            yield f"event: error\ndata: {error_payload}\n\n"
        except Exception as exc:
            error_ref = uuid.uuid4().hex[:8]
            logger.error(
                "SSE streaming error [ref=%s]: %s", error_ref, exc, exc_info=True
            )
            error_payload = json.dumps(
                {"error": f"Internal server error (reference={error_ref})"}
            )
            yield f"event: error\ndata: {error_payload}\n\n"
        finally:
            if stream is not None:
                aclose = getattr(stream, "aclose", None)
                if callable(aclose):
                    try:
                        await aclose()
                    except Exception:
                        pass

    return StreamingResponse(event_generator(), media_type="text/event-stream")


async def _handle_chat(
    kb_id: str,
    request: ChatRequest,
    client: AsyncDocIntelligence,
):
    fields_set = getattr(request, "model_fields_set", set())
    if request.agent_id is not None:
        use_kb = (
            request.use_knowledge_base if "use_knowledge_base" in fields_set else None
        )
        limit = request.limit if "limit" in fields_set else None
        min_score = request.min_score if "min_score" in fields_set else None
        max_per_doc = (
            request.max_per_document if "max_per_document" in fields_set else None
        )
        temp = request.temperature if "temperature" in fields_set else None
    else:
        use_kb = request.use_knowledge_base
        limit = request.limit
        min_score = request.min_score
        max_per_doc = request.max_per_document
        temp = request.temperature

    if request.stream:
        prepared = await client.rag_service.prepare_chat_stream(
            knowledge_base_id=kb_id,
            messages=request.messages,
            agent_id=request.agent_id,
            conversation_id=request.conversation_id,
            use_knowledge_base=use_kb,
            limit=limit,
            min_score=min_score,
            max_per_document=max_per_doc,
            filters=request.filters,
            search_mode=request.search_mode,
            rerank=request.rerank,
            expand_neighbors=request.expand_neighbors,
            rewrite_query=request.rewrite_query,
            agentic=request.agentic,
            max_agent_steps=request.max_agent_steps,
            llm_provider=request.llm_provider,
            llm_model=request.llm_model,
            max_tokens=request.max_tokens,
            temperature=temp,
        )
        return _sse_stream_response(
            lambda: client.rag_service.execute_prepared_stream(prepared)
        )

    return await client.chat(
        kb_id,
        request.messages,
        agent_id=request.agent_id,
        conversation_id=request.conversation_id,
        use_knowledge_base=use_kb,
        limit=limit,
        min_score=min_score,
        max_per_document=max_per_doc,
        filters=request.filters,
        search_mode=request.search_mode,
        rerank=request.rerank,
        expand_neighbors=request.expand_neighbors,
        rewrite_query=request.rewrite_query,
        llm_provider=request.llm_provider,
        llm_model=request.llm_model,
        max_tokens=request.max_tokens,
        temperature=temp,
    )


@router.post(
    "/knowledge-bases/{kb_id}/chat",
    response_model=ChatResponse,
    responses={
        200: {
            "description": "ChatResponse JSON, or SSE text/event-stream when stream=true",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
async def chat_with_knowledge_base(
    kb_id: str,
    request: ChatRequest,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Chat over a knowledge base using AI (optionally with an assigned agent_id)."""
    try:
        return await _handle_chat(kb_id, request, client)
    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        200: {
            "description": "ChatResponse JSON, or SSE text/event-stream when stream=true",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
async def chat_alias(
    request: ChatRequest,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Convenience chat endpoint accepting knowledge_base_id and/or agent_id."""
    if not request.knowledge_base_id:
        if request.agent_id:
            fields_set = getattr(request, "model_fields_set", set())
            agent_req = AgentChatRequest(
                messages=request.messages,
                conversation_id=request.conversation_id,
                knowledge_base_id=None,
                use_knowledge_base=(
                    request.use_knowledge_base
                    if "use_knowledge_base" in fields_set
                    else None
                ),
                stream=request.stream,
                limit=request.limit if "limit" in fields_set else None,
                min_score=request.min_score if "min_score" in fields_set else None,
                max_per_document=(
                    request.max_per_document
                    if "max_per_document" in fields_set
                    else None
                ),
                filters=request.filters,
                search_mode=request.search_mode,
                rerank=request.rerank,
                expand_neighbors=request.expand_neighbors,
                rewrite_query=request.rewrite_query,
                agentic=request.agentic,
                max_agent_steps=request.max_agent_steps,
                llm_provider=request.llm_provider,
                llm_model=request.llm_model,
                max_tokens=request.max_tokens,
                temperature=(
                    request.temperature if "temperature" in fields_set else None
                ),
            )
            return await chat_with_agent(request.agent_id, agent_req, client)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="knowledge_base_id or agent_id is required",
        )
    return await chat_with_knowledge_base(request.knowledge_base_id, request, client)


# ------------------------------------------------------------------
# Agents
# ------------------------------------------------------------------


@router.post(
    "/agents",
    response_model=AgentInfo,
    status_code=status.HTTP_201_CREATED,
)
async def create_agent(
    payload: AgentCreate,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Create a configurable AI Agent with a system prompt and KB binding(s)."""
    try:
        agent = await client.create_agent(
            payload.name,
            system_prompt=payload.system_prompt,
            description=payload.description,
            knowledge_base_ids=payload.resolved_knowledge_base_ids(),
            llm_provider=payload.llm_provider,
            llm_model=payload.llm_model,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            use_knowledge_base=payload.use_knowledge_base,
            retrieval_limit=payload.retrieval_limit,
            min_similarity_score=payload.min_similarity_score,
            max_per_document=payload.max_per_document,
            default_filters=payload.default_filters,
            metadata=payload.metadata,
        )
        logger.info("API created agent id=%s name=%s", agent.id, agent.name)
        return agent
    except Exception as exc:
        _raise_http_error(exc)


@router.get("/agents", response_model=AgentListResponse)
async def list_agents(
    knowledge_base_id: Optional[str] = Query(
        None, description="Optionally filter agents assigned to a specific KB."
    ),
    limit: Optional[int] = Query(None, gt=0, le=500),
    offset: int = Query(0, ge=0),
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """List configured agents."""
    try:
        agents = await client.list_agents(
            knowledge_base_id=knowledge_base_id, limit=limit, offset=offset
        )
        return AgentListResponse(total=len(agents), agents=agents)
    except Exception as exc:
        _raise_http_error(exc)


@router.get("/agents/{agent_id}", response_model=AgentInfo)
async def get_agent(
    agent_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Retrieve agent details by ID."""
    try:
        return await client.get_agent(agent_id)
    except Exception as exc:
        _raise_http_error(exc)


@router.patch("/agents/{agent_id}", response_model=AgentInfo)
async def update_agent(
    agent_id: str,
    payload: AgentUpdate,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Update an agent's system prompt, settings, or assigned knowledge bases."""
    try:
        fields_set = getattr(payload, "model_fields_set", set())
        return await client.update_agent(
            agent_id,
            name=payload.name,
            system_prompt=payload.system_prompt,
            description=(
                payload.description if "description" in fields_set else UNSET
            ),
            knowledge_base_ids=payload.resolved_knowledge_base_ids(),
            llm_provider=(
                payload.llm_provider if "llm_provider" in fields_set else UNSET
            ),
            llm_model=payload.llm_model if "llm_model" in fields_set else UNSET,
            temperature=(
                payload.temperature if "temperature" in fields_set else UNSET
            ),
            max_tokens=payload.max_tokens if "max_tokens" in fields_set else UNSET,
            use_knowledge_base=payload.use_knowledge_base,
            retrieval_limit=payload.retrieval_limit,
            min_similarity_score=(
                payload.min_similarity_score
                if "min_similarity_score" in fields_set
                else UNSET
            ),
            max_per_document=(
                payload.max_per_document if "max_per_document" in fields_set else UNSET
            ),
            default_filters=(
                payload.default_filters if "default_filters" in fields_set else UNSET
            ),
            metadata=payload.metadata,
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.delete("/agents/{agent_id}", response_model=DeleteResponse)
async def delete_agent(
    agent_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Delete an agent."""
    try:
        await client.delete_agent(agent_id)
        logger.info("API deleted agent id=%s", agent_id)
        return DeleteResponse(id=agent_id, resource="agent")
    except Exception as exc:
        _raise_http_error(exc)


@router.put(
    "/agents/{agent_id}/knowledge-bases/{kb_id}",
    response_model=AgentInfo,
)
async def assign_kb_to_agent(
    agent_id: str,
    kb_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Attach a knowledge base to an agent."""
    try:
        return await client.assign_knowledge_base(agent_id, kb_id)
    except Exception as exc:
        _raise_http_error(exc)


@router.delete(
    "/agents/{agent_id}/knowledge-bases/{kb_id}",
    response_model=AgentInfo,
)
async def unassign_kb_from_agent(
    agent_id: str,
    kb_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Detach a knowledge base from an agent."""
    try:
        return await client.unassign_knowledge_base(agent_id, kb_id)
    except Exception as exc:
        _raise_http_error(exc)


@router.post(
    "/agents/{agent_id}/chat",
    response_model=ChatResponse,
    responses={
        200: {
            "description": "ChatResponse JSON, or SSE text/event-stream when stream=true",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        }
    },
)
async def chat_with_agent(
    agent_id: str,
    request: AgentChatRequest,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Chat with a configured Agent within its assigned knowledge base(s)."""
    try:
        if request.stream:
            prepared = await client.rag_service.prepare_agent_stream(
                agent_id=agent_id,
                messages=request.messages,
                conversation_id=request.conversation_id,
                knowledge_base_id=request.knowledge_base_id,
                use_knowledge_base=request.use_knowledge_base,
                limit=request.limit,
                min_score=request.min_score,
                max_per_document=request.max_per_document,
                filters=request.filters,
                search_mode=request.search_mode,
                rerank=request.rerank,
                expand_neighbors=request.expand_neighbors,
                rewrite_query=request.rewrite_query,
                agentic=request.agentic,
                max_agent_steps=request.max_agent_steps,
                llm_provider=request.llm_provider,
                llm_model=request.llm_model,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )
            return _sse_stream_response(
                lambda: client.rag_service.execute_prepared_stream(prepared)
            )

        return await client.chat_with_agent(
            agent_id,
            request.messages,
            conversation_id=request.conversation_id,
            knowledge_base_id=request.knowledge_base_id,
            use_knowledge_base=request.use_knowledge_base,
            limit=request.limit,
            min_score=request.min_score,
            max_per_document=request.max_per_document,
            filters=request.filters,
            search_mode=request.search_mode,
            rerank=request.rerank,
            expand_neighbors=request.expand_neighbors,
            rewrite_query=request.rewrite_query,
            agentic=request.agentic,
            max_agent_steps=request.max_agent_steps,
            llm_provider=request.llm_provider,
            llm_model=request.llm_model,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.get(
    "/agents/{agent_id}/conversations",
    response_model=ConversationListResponse,
)
async def list_agent_conversations(
    agent_id: str,
    limit: Optional[int] = Query(None, gt=0, le=500),
    offset: int = Query(0, ge=0),
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """List conversations belonging to an agent."""
    try:
        convs = await client.list_agent_conversations(
            agent_id, limit=limit, offset=offset
        )
        return ConversationListResponse(
            agent_id=agent_id, total=len(convs), conversations=convs
        )
    except Exception as exc:
        _raise_http_error(exc)


# ------------------------------------------------------------------
# Conversations
# ------------------------------------------------------------------


@router.get(
    "/knowledge-bases/{kb_id}/conversations",
    response_model=ConversationListResponse,
)
async def list_kb_conversations(
    kb_id: str,
    limit: Optional[int] = Query(None, gt=0, le=500),
    offset: int = Query(0, ge=0),
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """List conversations for a knowledge base."""
    try:
        convs = await client.list_conversations(kb_id, limit=limit, offset=offset)
        return ConversationListResponse(
            knowledge_base_id=kb_id, total=len(convs), conversations=convs
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: str,
    limit: Optional[int] = Query(None, gt=0, le=500),
    offset: int = Query(0, ge=0),
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Get conversation history by ID."""
    try:
        return await client.get_conversation(
            conversation_id, limit=limit, offset=offset
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.delete("/conversations/{conversation_id}", response_model=DeleteResponse)
async def delete_conversation(
    conversation_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Delete a conversation."""
    try:
        await client.delete_conversation(conversation_id)
        return DeleteResponse(id=conversation_id, resource="conversation")
    except Exception as exc:
        _raise_http_error(exc)
