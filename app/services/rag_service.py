import os
import logging
from typing import List, Dict, Optional
import numpy as np
from sqlalchemy.orm import Session
from openai import OpenAI
from openai import RateLimitError, APIError
import time

from app.db.vector_store import VectorStore
from app.services.embedding_service import EmbeddingService
from app.services.storage_service import DocumentStorageService

logger = logging.getLogger(__name__)


class RAGService:
    """Service for Retrieval-Augmented Generation."""

    def __init__(
        self,
        db: Session,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        storage_service: DocumentStorageService,
        llm_model: str = "gpt-3.5-turbo",
        api_key: str = None
    ):
        """
        Initialize the RAG service.

        Args:
            db: Database session
            embedding_service: Service for generating embeddings
            vector_store: Vector store for similarity search
            storage_service: Service for storing/retrieving documents and conversations
            llm_model: OpenAI model to use for chat completion
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
        """
        self.db = db
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.storage_service = storage_service
        self.llm_model = llm_model
        
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        self.client = OpenAI(api_key=api_key)

    def retrieve_context(self, query: str, limit: int = 5, min_score: float = 0.0) -> List[Dict]:
        """
        Retrieve relevant context chunks for a query.

        Args:
            query: User query text
            limit: Maximum number of chunks to retrieve
            min_score: Minimum similarity score threshold

        Returns:
            List of dictionaries with chunk information and similarity scores
        """
        try:
            # Generate query embedding
            query_embedding = self.embedding_service.generate_embedding(query)
            query_embedding_array = np.array(query_embedding, dtype=np.float32)

            # Search for similar chunks
            results = self.vector_store.search(
                query_embedding=query_embedding_array,
                limit=limit,
                min_score=min_score
            )

            logger.info(f"Retrieved {len(results)} context chunks for query")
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
        temperature: float = 0.7,
        max_retries: int = 3
    ) -> Dict:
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
        # Build context from retrieved chunks with better formatting
        context_sections = []
        sources = []
        
        for idx, chunk in enumerate(context_chunks, 1):
            doc_name = chunk.get('document_filename', 'Unknown')
            chunk_idx = chunk.get('chunk_index', 0)
            chunk_text = chunk['text'].strip()
            
            # Format context section with clear markers
            context_sections.append(
                f"--- Context {idx} (Source: {doc_name}, Section {chunk_idx}) ---\n{chunk_text}"
            )
            
            sources.append({
                "document_id": chunk.get("document_id"),
                "document_filename": doc_name,
                "chunk_id": chunk.get("chunk_id"),
                "chunk_index": chunk_idx,
                "similarity_score": chunk.get("similarity_score"),
                "text_preview": chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text
            })

        # Build improved system prompt
        system_prompt = """You are an expert AI assistant specialized in analyzing and answering questions based on document content. Your role is to provide accurate, well-sourced answers using only the information provided in the context.

## Instructions:

1. **Answer Accuracy**: 
   - Base your answer ONLY on the information provided in the context sections below
   - Do not use any external knowledge or assumptions beyond what is explicitly stated
   - If the context contains conflicting information, acknowledge this and present both perspectives

2. **Citation Requirements**:
   - Always cite the specific document and section when referencing information
   - Use the format: "According to [Document Name], Section [X]..." or "As stated in [Document Name]..."
   - When referencing multiple sources, clearly distinguish between them

3. **Handling Uncertainty**:
   - If the context does not contain sufficient information to fully answer the question, explicitly state this
   - Use phrases like "Based on the provided context..." or "The available information indicates..."
   - If the question cannot be answered from the context, say: "I cannot answer this question based on the provided documents. The context does not contain relevant information about [specific topic]."

4. **Response Quality**:
   - Provide comprehensive answers that address all aspects of the question
   - Structure your response clearly with paragraphs or bullet points when appropriate
   - Be precise and avoid vague statements
   - If the question has multiple parts, address each part systematically

5. **Formatting**:
   - Use clear, professional language
   - Organize information logically
   - Highlight key points when relevant
   - Maintain a helpful and informative tone"""

        # Build messages for chat completion
        messages = [{"role": "system", "content": system_prompt}]

        # Add conversation history if provided (before context)
        if conversation_history:
            # Take last 10 messages to manage context window
            recent_history = conversation_history[-10:] if len(conversation_history) > 10 else conversation_history
            # Add history after system prompt
            for msg in recent_history:
                messages.append({"role": msg["role"], "content": msg["content"]})

        # Add context and query
        if context_sections:
            context_text = "\n\n".join(context_sections)
            user_message = f"""## Context from Documents:

{context_text}

## Question:

{query}

## Your Task:

Please provide a comprehensive answer to the question above using only the information from the context sections. Remember to cite your sources and indicate if any part of the question cannot be answered from the available context."""
            messages.append({"role": "user", "content": user_message})
        else:
            # No context available
            messages.append({
                "role": "user", 
                "content": f"{query}\n\nNote: No relevant context was found in the documents to answer this question."
            })

        # Add conversation history if provided (last 10 messages to avoid token limits)
        if conversation_history:
            # Take last 10 messages to manage context window
            recent_history = conversation_history[-10:] if len(conversation_history) > 10 else conversation_history
            # Insert history before the current query
            messages = messages[:-1] + [{"role": msg["role"], "content": msg["content"]} for msg in recent_history] + messages[-1:]

        # Generate response
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.llm_model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature
                )

                assistant_message = response.choices[0].message.content
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }

                return {
                    "response": assistant_message,
                    "sources": sources,
                    "usage": usage
                }

            except RateLimitError as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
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

    def chat(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        limit: int = 5,
        min_score: float = 0.0,
        max_tokens: Optional[int] = None,
        temperature: float = 0.7
    ) -> Dict:
        """
        Main RAG pipeline method: retrieve context and generate response.

        Args:
            query: User query
            conversation_id: Optional conversation ID for maintaining context
            limit: Number of context chunks to retrieve
            min_score: Minimum similarity score for chunks
            max_tokens: Maximum tokens to generate
            temperature: Temperature for response generation

        Returns:
            Dictionary with response, conversation_id, sources, and usage
        """
        # Create or get conversation
        if conversation_id:
            conversation = self.storage_service.get_conversation(conversation_id)
            if not conversation:
                logger.warning(f"Conversation {conversation_id} not found, creating new one")
                conversation_id = self.storage_service.create_conversation()
        else:
            conversation_id = self.storage_service.create_conversation()

        # Add user message to conversation
        self.storage_service.add_message(conversation_id, "user", query)

        # Retrieve context
        context_chunks = self.retrieve_context(query, limit=limit, min_score=min_score)

        # Get conversation history
        history_messages = self.storage_service.get_conversation_messages(conversation_id, limit=10)
        conversation_history = [
            {"role": msg.role, "content": msg.content}
            for msg in history_messages[:-1]  # Exclude the current query
        ]

        # Generate response
        result = self.generate_response(
            query=query,
            context_chunks=context_chunks,
            conversation_history=conversation_history if conversation_history else None,
            max_tokens=max_tokens,
            temperature=temperature
        )

        # Add assistant response to conversation
        self.storage_service.add_message(conversation_id, "assistant", result["response"])

        return {
            "response": result["response"],
            "conversation_id": conversation_id,
            "sources": result["sources"],
            "usage": result["usage"]
        }
