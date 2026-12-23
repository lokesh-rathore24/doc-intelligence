"""FastAPI REST endpoints for Knowledge Bases, Document Uploads, Search, and Chat."""

from __future__ import annotations

import json
import logging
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

from app.api.dependencies import get_doc_intelligence
from app.api.models import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationListResponse,
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    KnowledgeBaseCreate,
    KnowledgeBaseInfo,
    KnowledgeBaseListResponse,
    KnowledgeBaseUpdate,
    SearchRequest,
    SearchResponse,
    UploadDocumentsResponse,
)
from doc_intelligence import (
    AsyncDocIntelligence,
    ConfigurationError,
    ConflictError,
    ExtractionError,
    NotFoundError,
    UnsupportedFileError,
    ValidationError,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _raise_http_error(exc: Exception) -> None:
    if isinstance(exc, NotFoundError):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, ConflictError):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, UnsupportedFileError):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)
        )
    if isinstance(exc, (ValidationError, ExtractionError, ValueError)):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    if isinstance(exc, ConfigurationError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )
    logger.error("Unhandled API error: %s", exc, exc_info=True)
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Internal server error: {exc}",
    )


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
        return await client.create_knowledge_base(
            payload.name,
            description=payload.description,
            system_prompt=payload.system_prompt,
            embedding_model=payload.embedding_model,
            llm_model=payload.llm_model,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            min_chunk_size=payload.min_chunk_size,
            chunking_strategy=payload.chunking_strategy,
            metadata=payload.metadata,
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.get("/knowledge-bases", response_model=KnowledgeBaseListResponse)
async def list_knowledge_bases(
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """List all knowledge bases."""
    try:
        kbs = await client.list_knowledge_bases()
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
        return await client.update_knowledge_base(
            kb_id,
            name=payload.name,
            description=payload.description,
            system_prompt=payload.system_prompt,
            llm_model=payload.llm_model,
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
    data: bytes,
    chunking_strategy: Optional[str],
    metadata: Optional[Dict[str, Any]],
) -> None:
    try:
        await client.process_pending_document(
            kb_id,
            doc_id,
            data,
            chunking_strategy=chunking_strategy,
            extra_metadata=metadata,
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

        uploaded_docs: List[DocumentInfo] = []
        for upload in files:
            raw_bytes = await upload.read()
            filename = upload.filename or "document.txt"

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
                if should_process:
                    background_tasks.add_task(
                        _run_background_ingestion,
                        client,
                        kb_id,
                        doc_info.id,
                        raw_data,
                        chunking_strategy,
                        parsed_meta,
                    )
                uploaded_docs.append(doc_info)
            else:
                doc_info = await client.upload_document(
                    kb_id,
                    raw_bytes,
                    filename=filename,
                    metadata=parsed_meta,
                    chunking_strategy=chunking_strategy,
                    deduplicate=deduplicate,
                )
                uploaded_docs.append(doc_info)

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
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """List all documents inside a knowledge base."""
    try:
        docs = await client.list_documents(kb_id)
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
        return DeleteResponse(id=document_id, resource="document")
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


async def _handle_chat(
    kb_id: str,
    request: ChatRequest,
    client: AsyncDocIntelligence,
):
    if request.stream:
        # Validate KB and conversation eagerly before opening SSE stream
        await client.get_knowledge_base(kb_id)

        async def event_generator():
            try:
                async for chunk in client.chat_stream(
                    kb_id,
                    request.messages,
                    conversation_id=request.conversation_id,
                    use_knowledge_base=request.use_knowledge_base,
                    limit=request.limit,
                    min_score=request.min_score,
                    max_per_document=request.max_per_document,
                    filters=request.filters,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                ):
                    yield f"data: {chunk.model_dump_json()}\n\n"
            except Exception as exc:
                error_payload = json.dumps({"error": str(exc)})
                yield f"event: error\ndata: {error_payload}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    return await client.chat(
        kb_id,
        request.messages,
        conversation_id=request.conversation_id,
        use_knowledge_base=request.use_knowledge_base,
        limit=request.limit,
        min_score=request.min_score,
        max_per_document=request.max_per_document,
        filters=request.filters,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
    )


@router.post("/knowledge-bases/{kb_id}/chat", response_model=ChatResponse)
async def chat_with_knowledge_base(
    kb_id: str,
    request: ChatRequest,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Chat over a knowledge base using AI (supports streaming via stream=true)."""
    try:
        return await _handle_chat(kb_id, request, client)
    except Exception as exc:
        _raise_http_error(exc)


@router.post("/chat", response_model=ChatResponse)
async def chat_alias(
    request: ChatRequest,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Convenience chat endpoint accepting knowledge_base_id in request body."""
    if not request.knowledge_base_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="knowledge_base_id is required",
        )
    return await chat_with_knowledge_base(request.knowledge_base_id, request, client)


# ------------------------------------------------------------------
# Conversations
# ------------------------------------------------------------------


@router.get(
    "/knowledge-bases/{kb_id}/conversations",
    response_model=ConversationListResponse,
)
async def list_kb_conversations(
    kb_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """List conversations for a knowledge base."""
    try:
        convs = await client.list_conversations(kb_id)
        return ConversationListResponse(
            knowledge_base_id=kb_id, total=len(convs), conversations=convs
        )
    except Exception as exc:
        _raise_http_error(exc)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: str,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Get conversation history by ID."""
    try:
        return await client.get_conversation(conversation_id)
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
