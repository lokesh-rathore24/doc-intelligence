import logging

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.models import (ChatMessage, ChatRequest, ChatResponse,
                            DocumentChunk, SearchRequest, SearchResponse)
from app.db.database import get_db
from app.db.vector_store import VectorStore
from app.services.embedding_service import EmbeddingService
from app.services.rag_service import RAGService
from app.services.storage_service import DocumentStorageService

logger = logging.getLogger(__name__)

router = APIRouter()


def get_embedding_service() -> EmbeddingService:
    """Dependency to get embedding service."""
    return EmbeddingService()


def get_storage_service(db: Session = Depends(get_db)) -> DocumentStorageService:
    """Dependency to get storage service."""
    return DocumentStorageService(db)


def get_vector_store(
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> VectorStore:
    """Dependency to get vector store."""
    return VectorStore(db, embedding_service)


def get_rag_service(
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: VectorStore = Depends(get_vector_store),
    storage_service: DocumentStorageService = Depends(get_storage_service),
) -> RAGService:
    """Dependency to get RAG service."""
    return RAGService(db, embedding_service, vector_store, storage_service)


@router.post("/chat", response_model=ChatResponse, status_code=status.HTTP_200_OK)
async def chat(
    request: ChatRequest,
    rag_service: RAGService = Depends(get_rag_service),
    storage_service: DocumentStorageService = Depends(get_storage_service),
):
    """
    Chat endpoint for asking questions and getting answers with source citations.

    Supports conversation history by providing a conversation_id.
    """
    try:
        if not request.messages:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one message is required",
            )

        user_messages = [msg for msg in request.messages if msg.role == "user"]
        if not user_messages:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one user message is required",
            )

        query = user_messages[-1].content

        conversation_id = request.conversation_id

        # Prepare conversation history from request messages (excluding the last user message)
        # This ensures we use the most up-to-date conversation context
        request_history = []
        if len(request.messages) > 1:
            # Get all messages except the last one (which is the current query)
            request_history = [
                {"role": msg.role, "content": msg.content}
                for msg in request.messages[:-1]
            ]

        result = rag_service.chat(
            query=query,
            conversation_id=conversation_id,
            request_history=request_history,
            limit=5,
            min_score=0.0,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )

        response_message = ChatMessage(role="assistant", content=result["response"])

        return ChatResponse(
            message=response_message,
            conversation_id=result["conversation_id"],
            sources=result["sources"],
            usage=result["usage"],
        )

    except ValueError as e:
        logger.error(f"Validation error in chat endpoint: {e}")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.get("/conversations/{conversation_id}", status_code=status.HTTP_200_OK)
async def get_conversation(
    conversation_id: str,
    storage_service: DocumentStorageService = Depends(get_storage_service),
):
    """
    Get conversation history by conversation ID.
    """
    try:
        conversation = storage_service.get_conversation(conversation_id)
        if not conversation:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation {conversation_id} not found",
            )

        messages = storage_service.get_conversation_messages(conversation_id)

        return {
            "conversation_id": conversation_id,
            "created_at": conversation.created_at,
            "updated_at": conversation.updated_at,
            "messages": [
                {
                    "id": msg.id,
                    "role": msg.role,
                    "content": msg.content,
                    "created_at": msg.created_at,
                }
                for msg in messages
            ],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            f"Error getting conversation {conversation_id}: {e}", exc_info=True
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.get("/documents", status_code=status.HTTP_200_OK)
async def list_documents(
    storage_service: DocumentStorageService = Depends(get_storage_service),
):
    """
    List all documents in the knowledge base.
    """
    try:
        documents = storage_service.get_all_documents()

        return {
            "total": len(documents),
            "documents": [
                {
                    "id": doc.id,
                    "filename": doc.filename,
                    "file_path": doc.file_path,
                    "uploaded_at": doc.uploaded_at,
                    "metadata": doc.meta_data or {},
                }
                for doc in documents
            ],
        }

    except Exception as e:
        logger.error(f"Error listing documents: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.get("/documents/{document_id}", status_code=status.HTTP_200_OK)
async def get_document(
    document_id: str,
    storage_service: DocumentStorageService = Depends(get_storage_service),
):
    """
    Get document details by document ID.
    """
    try:
        document = storage_service.get_document(document_id)
        if not document:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document {document_id} not found",
            )

        chunks = storage_service.get_chunks_by_document(document_id)

        return {
            "id": document.id,
            "filename": document.filename,
            "file_path": document.file_path,
            "uploaded_at": document.uploaded_at,
            "metadata": document.meta_data or {},
            "chunk_count": len(chunks),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting document {document_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.post("/search", response_model=SearchResponse, status_code=status.HTTP_200_OK)
async def search(
    request: SearchRequest,
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: VectorStore = Depends(get_vector_store),
):
    """
    Vector search endpoint for finding similar document chunks.
    Useful for testing and debugging the retrieval system.
    """
    try:
        # Generate query embedding
        query_embedding = embedding_service.generate_embedding(request.query)
        query_embedding_array = np.array(query_embedding, dtype=np.float32)

        # Search
        results = vector_store.search(
            query_embedding=query_embedding_array,
            limit=request.limit,
            min_score=request.min_score,
            filters=request.filters,
        )

        # Format results
        document_chunks = [
            DocumentChunk(
                chunk_id=result["chunk_id"],
                text=result["text"],
                metadata={
                    "document_id": result.get("document_id"),
                    "document_filename": result.get("document_filename"),
                    "chunk_index": result.get("chunk_index"),
                    **result.get("metadata", {}),
                },
                similarity_score=result.get("similarity_score"),
            )
            for result in results
        ]

        return SearchResponse(
            query=request.query,
            results=document_chunks,
            total_found=len(document_chunks),
        )

    except ValueError as e:
        logger.error(f"Validation error in search endpoint: {e}")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"Error in search endpoint: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )
