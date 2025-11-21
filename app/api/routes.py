import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import (
    get_conversation_service,
    get_rag_service,
    get_search_service,
    get_storage_service,
)
from app.api.models import (ChatMessage, ChatRequest, ChatResponse,
                            SearchRequest, SearchResponse)
from app.services.conversation_service import ConversationService
from app.services.rag_service import RAGService
from app.services.search_service import SearchService
from app.services.storage_service import DocumentStorageService

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/chat", response_model=ChatResponse, status_code=status.HTTP_200_OK)
async def chat(
    request: ChatRequest,
    rag_service: RAGService = Depends(get_rag_service),
):
    """
    Chat endpoint for asking questions and getting answers with source citations.

    Supports conversation history by providing a conversation_id.
    """
    try:
        result = await rag_service.process_chat_request(request)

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


@router.get("/conversations", status_code=status.HTTP_200_OK)
async def list_conversations(
    conversation_service: ConversationService = Depends(get_conversation_service),
):
    """
    List all conversations, ordered by most recently updated.
    """
    try:
        return await conversation_service.get_conversations_list()

    except Exception as e:
        logger.error(f"Error listing conversations: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.get("/conversations/{conversation_id}", status_code=status.HTTP_200_OK)
async def get_conversation(
    conversation_id: str,
    conversation_service: ConversationService = Depends(get_conversation_service),
):
    """
    Get conversation history by conversation ID.
    """
    try:
        return await conversation_service.get_conversation_details(conversation_id)

    except ValueError as e:
        logger.error(f"Conversation not found: {e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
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
        return await storage_service.get_documents_list()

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
        return await storage_service.get_document_details(document_id)

    except ValueError as e:
        logger.error(f"Document not found: {e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    except Exception as e:
        logger.error(f"Error getting document {document_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}",
        )


@router.post("/search", response_model=SearchResponse, status_code=status.HTTP_200_OK)
async def search(
    request: SearchRequest,
    search_service: SearchService = Depends(get_search_service),
):
    """
    Vector search endpoint for finding similar document chunks.
    Useful for testing and debugging the retrieval system.
    """
    try:
        return await search_service.search_documents(
            query=request.query,
            limit=request.limit,
            min_score=request.min_score,
            filters=request.filters,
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
