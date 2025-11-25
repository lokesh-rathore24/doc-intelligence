"""Retrieval-Augmented Generation service: retrieves relevant context and generates responses using LLM."""

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from openai import APIError, OpenAI, RateLimitError

from app.api.models import ChatMessage, ChatRequest, ChatResponse
from app.constants import (
    CONVERSATION_HISTORY_LIMIT,
    DEFAULT_LLM_MODEL,
    DEFAULT_MAX_PER_DOCUMENT,
    DEFAULT_MAX_PER_DOCUMENT_LARGE,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MIN_SIMILARITY_SCORE,
    DEFAULT_RETRIEVAL_LIMIT,
    DEFAULT_RETRIEVAL_LIMIT_LARGE,
    DEFAULT_TEMPERATURE,
    SHORT_QUERY_THRESHOLD,
    TEXT_PREVIEW_LENGTH,
)
from app.db.vector_store import VectorStore
from app.prompts import (
    SYSTEM_PROMPT,
    USER_MESSAGE_NO_CONTEXT_NO_HISTORY,
    USER_MESSAGE_NO_CONTEXT_WITH_HISTORY,
    USER_MESSAGE_WITH_CONTEXT_AND_HISTORY,
    USER_MESSAGE_WITH_CONTEXT_NO_HISTORY,
)
from app.services.conversation_service import ConversationService
from app.services.embedding_service import EmbeddingService
from app.services.storage_service import DocumentStorageService

logger = logging.getLogger(__name__)


class RAGService:
    """Service for Retrieval-Augmented Generation."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        storage_service: DocumentStorageService,
        conversation_service: ConversationService,
        llm_model: str = DEFAULT_LLM_MODEL,
        api_key: str = None,
    ):
        """
        Initialize the RAG service.

        Args:
            embedding_service: Service for generating embeddings
            vector_store: Vector store for similarity search
            storage_service: Service for storing/retrieving documents
            conversation_service: Service for managing conversations and messages
            llm_model: OpenAI model to use for chat completion
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
        """
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.storage_service = storage_service
        self.conversation_service = conversation_service
        self.llm_model = llm_model

        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        self.client = OpenAI(api_key=api_key)

    async def retrieve_context(
        self,
        query: str,
        limit: int = DEFAULT_RETRIEVAL_LIMIT_LARGE,
        min_score: float = DEFAULT_MIN_SIMILARITY_SCORE,
        max_per_document: int = DEFAULT_MAX_PER_DOCUMENT_LARGE,
    ) -> List[Dict]:
        """
        Retrieve relevant context chunks for a query with document diversity.

        Args:
            query: User query text
            limit: Maximum number of chunks to retrieve
            min_score: Minimum similarity score threshold
            max_per_document: Maximum chunks per document (ensures diversity across documents)

        Returns:
            List of dictionaries with chunk information and similarity scores
        """
        try:
            # Generate query embedding
            query_embedding = self.embedding_service.generate_embedding(query)
            query_embedding_array = np.array(query_embedding, dtype=np.float32)

            # Search for similar chunks with document diversity
            # This ensures we get results from multiple documents, not just the top one
            results = await self.vector_store.search(
                query_embedding=query_embedding_array,
                limit=limit,
                min_score=min_score,
                max_per_document=max_per_document,  # Limit chunks per document for diversity
            )

            logger.info(
                f"Retrieved {len(results)} context chunks from {len({r.get('document_filename') for r in results})} documents"
            )
            return results

        except Exception as e:
            logger.error(f"Error retrieving context: {e}")
            return []

    def generate_response(
        self,
        query: str,
        context_chunks: List[Dict],
        conversation_history: Optional[List[Dict]] = None,
        max_tokens: Optional[int] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> Dict[str, Any]:
        """
        Generate a response using retrieved context and conversation history.

        Args:
            query: User query
            context_chunks: Retrieved context chunks
            conversation_history: Previous messages in the conversation
            max_tokens: Maximum tokens to generate
            temperature: Temperature for response generation
            max_retries: Maximum number of retry attempts

        Returns:
            Dictionary with response text, sources, and usage information
        """
        # Build context sections and sources from chunks
        context_sections, sources = self._build_context_sections_and_sources(
            context_chunks
        )

        # Build messages for chat completion
        messages = self._build_messages(query, context_sections, conversation_history)

        # Call LLM with retry logic
        assistant_message, usage = self._call_llm_with_retry(
            messages, max_tokens, temperature, max_retries
        )

        return {
            "response": assistant_message,
            "sources": sources,
            "usage": usage,
        }

    def _build_context_sections_and_sources(
        self, context_chunks: List[Dict]
    ) -> Tuple[List[str], List[Dict]]:
        """
        Build context sections and sources from retrieved chunks.

        Args:
            context_chunks: List of context chunk dictionaries

        Returns:
            Tuple of (context_sections, sources) lists
        """
        context_sections: List[str] = []
        sources: List[Dict] = []

        for idx, chunk in enumerate(context_chunks, 1):
            doc_name = chunk.get("document_filename", "Unknown")
            chunk_idx = chunk.get("chunk_index", 0)
            chunk_text = chunk["text"].strip()

            # Format context section with clear markers
            context_sections.append(
                f"--- Context {idx} (Source: {doc_name}, Section {chunk_idx}) ---\n{chunk_text}"
            )

            # Build source metadata
            sources.append(
                {
                    "document_id": chunk.get("document_id"),
                    "document_filename": doc_name,
                    "chunk_id": chunk.get("chunk_id"),
                    "chunk_index": chunk_idx,
                    "similarity_score": chunk.get("similarity_score"),
                    "text_preview": (
                        chunk_text[:TEXT_PREVIEW_LENGTH] + "..."
                        if len(chunk_text) > TEXT_PREVIEW_LENGTH
                        else chunk_text
                    ),
                }
            )

        return context_sections, sources

    def _get_system_prompt(self) -> str:
        """
        Get the system prompt for the LLM.

        Returns:
            System prompt string
        """
        return SYSTEM_PROMPT

    def _build_messages(
        self,
        query: str,
        context_sections: List[str],
        conversation_history: Optional[List[Dict]],
    ) -> List[Dict[str, str]]:
        """
        Build messages list for LLM chat completion.

        Args:
            query: User query
            context_sections: Formatted context sections
            conversation_history: Previous conversation messages

        Returns:
            List of message dictionaries
        """
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self._get_system_prompt()}
        ]

        # Extract and limit conversation history
        recent_history = self._get_recent_history(conversation_history)

        # Add conversation history after system prompt
        if recent_history:
            logger.info(
                f"Including {len(recent_history)} messages from conversation history"
            )
            for msg in recent_history:
                # Ensure message has required fields
                if "role" in msg and "content" in msg:
                    messages.append({"role": msg["role"], "content": msg["content"]})

        # Build user message based on whether context and history are available
        has_history = bool(recent_history)
        if context_sections:
            context_text = "\n\n".join(context_sections)
            user_message = self._build_user_message_with_context(
                context_text, query, has_history
            )
        else:
            user_message = self._build_user_message_no_context(
                query, has_history, recent_history
            )

        messages.append({"role": "user", "content": user_message})

        return messages

    def _call_llm_with_retry(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int],
        temperature: float,
        max_retries: int,
    ) -> Tuple[str, Dict[str, int]]:
        """
        Call LLM with retry logic for rate limits and errors.

        Args:
            messages: List of messages for chat completion
            max_tokens: Maximum tokens to generate
            temperature: Temperature for response generation
            max_retries: Maximum number of retry attempts

        Returns:
            Tuple of (assistant_message, usage_dict)

        Raises:
            ExternalAPIError: If API call fails after retries
        """
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.llm_model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )

                assistant_message = response.choices[0].message.content
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }

                return assistant_message, usage

            except RateLimitError as e:
                if attempt < max_retries - 1:
                    wait_time = 2**attempt
                    logger.warning(f"Rate limit hit, retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Rate limit error after {max_retries} attempts: {e}")
                    raise
            except APIError as e:
                logger.error(f"OpenAI API error: {e}")
                raise
            except Exception as e:
                logger.error(f"Unexpected error generating response: {e}")
                raise

    def _get_recent_history(
        self, conversation_history: Optional[List[Dict]]
    ) -> List[Dict]:
        """Extract recent conversation history within limit."""
        if not conversation_history:
            return []
        return (
            conversation_history[-CONVERSATION_HISTORY_LIMIT:]
            if len(conversation_history) > CONVERSATION_HISTORY_LIMIT
            else conversation_history
        )

    def _build_user_message_with_context(
        self, context_text: str, query: str, has_history: bool
    ) -> str:
        """Build user message when context is available."""
        if has_history:
            return USER_MESSAGE_WITH_CONTEXT_AND_HISTORY.format(
                context_text=context_text, query=query
            )
        else:
            return USER_MESSAGE_WITH_CONTEXT_NO_HISTORY.format(
                context_text=context_text, query=query
            )

    def _build_user_message_no_context(
        self,
        query: str,
        has_history: bool,
        conversation_history: Optional[List[Dict]] = None,
    ) -> str:
        """Build user message when no context is available."""
        if has_history:
            return USER_MESSAGE_NO_CONTEXT_WITH_HISTORY.format(
                query=query, conversation_history=conversation_history
            )
        else:
            return USER_MESSAGE_NO_CONTEXT_NO_HISTORY.format(query=query)

    async def chat(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        request_history: Optional[List[Dict]] = None,
        limit: int = DEFAULT_RETRIEVAL_LIMIT,
        min_score: float = DEFAULT_MIN_SIMILARITY_SCORE,
        max_tokens: Optional[int] = None,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> Dict:
        """
        Main RAG pipeline method: retrieve context and generate response.

        Args:
            query: User query
            conversation_id: Optional conversation ID for maintaining context
            request_history: Optional conversation history from the request (most recent messages)
            limit: Number of context chunks to retrieve
            min_score: Minimum similarity score for chunks
            max_tokens: Maximum tokens to generate
            temperature: Temperature for response generation

        Returns:
            Dictionary with response, conversation_id, sources, and usage
        """
        # Create or get conversation
        if conversation_id:
            conversation = await self.conversation_service.get_conversation(
                conversation_id
            )
            if not conversation:
                logger.warning(
                    f"Conversation {conversation_id} not found, creating new one"
                )
                conversation_id = await self.conversation_service.create_conversation()
        else:
            conversation_id = await self.conversation_service.create_conversation()

        # Build comprehensive conversation history
        conversation_history = []

        if request_history:
            # Use request history as it's the most up-to-date
            conversation_history = request_history
            logger.info(
                f"Using {len(conversation_history)} messages from request history"
            )
        else:
            # Fallback to DB history if no request history provided
            history_messages = (
                await self.conversation_service.get_conversation_messages(
                    conversation_id, limit=CONVERSATION_HISTORY_LIMIT
                )
            )
            conversation_history = [
                {"role": msg.role, "content": msg.content} for msg in history_messages
            ]
            logger.info(f"Using {len(conversation_history)} messages from DB history")

        # Add user message to conversation (for persistence)
        await self.conversation_service.add_message(conversation_id, "user", query)

        # Retrieve context - use query for retrieval, but consider conversation context
        # For follow-up questions, we might want to enhance the query with context
        retrieval_query = query
        if conversation_history and len(conversation_history) > 0:
            # If this is a follow-up question, we can enhance retrieval
            # by including relevant context from recent conversation
            last_assistant_msg = None
            for msg in reversed(conversation_history):
                if msg.get("role") == "assistant":
                    last_assistant_msg = msg.get("content", "")
                    break

            # For very short queries that might be follow-ups, enhance with context
            if len(query.split()) < SHORT_QUERY_THRESHOLD and last_assistant_msg:
                # This might be a follow-up, but we'll still use the query as-is for retrieval
                # The LLM will use conversation history to understand context
                pass

        # Retrieve context with document diversity
        context_chunks = await self.retrieve_context(
            retrieval_query,
            limit=limit,
            min_score=min_score,
            max_per_document=DEFAULT_MAX_PER_DOCUMENT,  # Ensure we get chunks from multiple documents
        )

        # Generate response with full conversation history
        result = self.generate_response(
            query=query,
            context_chunks=context_chunks,
            conversation_history=conversation_history if conversation_history else None,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        # Add assistant response to conversation (for persistence)
        await self.conversation_service.add_message(
            conversation_id, "assistant", result["response"]
        )

        return {
            "response": result["response"],
            "conversation_id": conversation_id,
            "sources": result["sources"],
            "usage": result["usage"],
        }

    async def process_chat_request(self, request: ChatRequest) -> ChatResponse:
        """
        Process a chat request by extracting user messages, validating, and preparing conversation history.

        Args:
            request: ChatRequest object containing messages and parameters

        Returns:
            ChatResponse object with message, conversation_id, sources, and usage

        Raises:
            ValueError: If no user messages are found in the request
        """
        # Extract user messages from request
        user_messages = [msg for msg in request.messages if msg.role == "user"]
        if not user_messages:
            raise ValueError("At least one user message is required")

        # Extract query from last user message
        query = user_messages[-1].content

        # Prepare conversation history from request messages (excluding the last user message)
        # This ensures we use the most up-to-date conversation context
        request_history = []
        if len(request.messages) > 1:
            # Get all messages except the last one (which is the current query)
            request_history = [
                {"role": msg.role, "content": msg.content}
                for msg in request.messages[:-1]
            ]

        # Call the chat method with processed parameters
        result = await self.chat(
            query=query,
            conversation_id=request.conversation_id,
            request_history=request_history,
            limit=DEFAULT_RETRIEVAL_LIMIT,
            min_score=DEFAULT_MIN_SIMILARITY_SCORE,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )

        # Build ChatResponse object
        response_message = ChatMessage(role="assistant", content=result["response"])

        return ChatResponse(
            message=response_message,
            conversation_id=result["conversation_id"],
            sources=result["sources"],
            usage=result["usage"],
        )
