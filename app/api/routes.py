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
    ProviderError,
    UnsupportedFileError,
    ValidationError,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _raise_http_error(exc: Exception) -> None:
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
            llm_provider=payload.llm_provider,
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

        logger.info(
            "API uploading %d document(s) to kb_id=%s async_process=%s",
            len(files),
            kb_id,
            async_process,
        )
        uploaded_docs: List[DocumentInfo] = []
        for upload in files:
            filename = upload.filename or "document.txt"
            try:
                raw_bytes = await upload.read()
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
                del raw_bytes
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
        logger.info("API deleted document id=%s kb_id=%s", document_id, kb_id)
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


def _sse_stream_response(async_iter_factory) -> StreamingResponse:
    async def event_generator():
        try:
            async for chunk in async_iter_factory():
                yield f"data: {chunk.model_dump_json()}\n\n"
        except Exception as exc:
            logger.error("SSE streaming error: %s", exc, exc_info=True)
            error_payload = json.dumps({"error": str(exc)})
            yield f"event: error\ndata: {error_payload}\n\n"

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
        await client.get_knowledge_base(kb_id)
        if request.agent_id is not None:
            agent = await client.get_agent(request.agent_id)
            if kb_id not in agent.knowledge_base_ids:
                raise ValidationError(
                    f"Knowledge base '{kb_id}' is not configured for agent '{agent.name}'"
                )
        if request.conversation_id is not None:
            await client.get_conversation(
                request.conversation_id, kb_id=kb_id, agent_id=request.agent_id
            )

        return _sse_stream_response(
            lambda: client.chat_stream(
                kb_id,
                request.messages,
                agent_id=request.agent_id,
                conversation_id=request.conversation_id,
                use_knowledge_base=use_kb,
                limit=limit,
                min_score=min_score,
                max_per_document=max_per_doc,
                filters=request.filters,
                llm_provider=request.llm_provider,
                llm_model=request.llm_model,
                max_tokens=request.max_tokens,
                temperature=temp,
            )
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
        llm_provider=request.llm_provider,
        llm_model=request.llm_model,
        max_tokens=request.max_tokens,
        temperature=temp,
    )


@router.post("/knowledge-bases/{kb_id}/chat", response_model=ChatResponse)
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


@router.post("/chat", response_model=ChatResponse)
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
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """List configured agents."""
    try:
        agents = await client.list_agents(knowledge_base_id=knowledge_base_id)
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
        return await client.update_agent(
            agent_id,
            name=payload.name,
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


@router.post("/agents/{agent_id}/chat", response_model=ChatResponse)
async def chat_with_agent(
    agent_id: str,
    request: AgentChatRequest,
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """Chat with a configured Agent within its assigned knowledge base(s)."""
    try:
        if request.stream:
            agent = await client.get_agent(agent_id)
            if (
                request.knowledge_base_id is not None
                and request.knowledge_base_id not in agent.knowledge_base_ids
            ):
                raise ValidationError(
                    f"Knowledge base '{request.knowledge_base_id}' is not configured for agent '{agent.name}'"
                )
            if request.conversation_id is not None:
                await client.get_conversation(
                    request.conversation_id,
                    kb_id=request.knowledge_base_id,
                    agent_id=agent_id,
                )

            return _sse_stream_response(
                lambda: client.chat_with_agent_stream(
                    agent_id,
                    request.messages,
                    conversation_id=request.conversation_id,
                    knowledge_base_id=request.knowledge_base_id,
                    use_knowledge_base=request.use_knowledge_base,
                    limit=request.limit,
                    min_score=request.min_score,
                    max_per_document=request.max_per_document,
                    filters=request.filters,
                    llm_provider=request.llm_provider,
                    llm_model=request.llm_model,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                )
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
    client: AsyncDocIntelligence = Depends(get_doc_intelligence),
):
    """List conversations belonging to an agent."""
    try:
        convs = await client.list_agent_conversations(agent_id)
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
