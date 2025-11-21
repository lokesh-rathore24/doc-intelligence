import logging
import uuid
from datetime import datetime
from typing import Dict, List, Optional

from sqlalchemy import select

from app.db.models import Chunk, Conversation, Document, Message
from app.db.session import session, transactional

logger = logging.getLogger(__name__)


class DocumentStorageService:
    """Service for storing and retrieving documents and chunks."""

    def __init__(self):
        """
        Initialize the document storage service.
        Uses session from context (set by middleware).
        """
        pass

    @transactional
    async def store_document(
        self, filename: str, file_path: str, chunks: List[Dict], metadata: Dict = None
    ) -> str:
        """
        Store a document and its chunks in the database.

        Args:
            filename: Name of the document file
            file_path: Path to the document file
            chunks: List of chunk dictionaries with 'text' and 'metadata' keys
            metadata: Optional document metadata

        Returns:
            Document ID
        """
        document_id = str(uuid.uuid4())

        document = Document(
            id=document_id,
            filename=filename,
            file_path=file_path,
            meta_data=metadata or {},
        )

        session.add(document)

        # Store chunks
        for idx, chunk_data in enumerate(chunks):
            chunk_id = str(uuid.uuid4())
            chunk = Chunk(
                id=chunk_id,
                document_id=document_id,
                text=chunk_data["text"],
                chunk_index=idx,
                meta_data=chunk_data.get("metadata", {}),
            )
            session.add(chunk)

        logger.info(f"Stored document {filename} with {len(chunks)} chunks")
        return document_id

    async def get_document(self, document_id: str) -> Optional[Document]:
        """
        Retrieve a document by ID.

        Args:
            document_id: Document ID

        Returns:
            Document object or None if not found
        """
        result = await session.execute(
            select(Document).filter(Document.id == document_id)
        )
        return result.scalar_one_or_none()

    async def get_all_documents(self) -> List[Document]:
        """
        Retrieve all documents.

        Returns:
            List of Document objects
        """
        result = await session.execute(select(Document))
        return list(result.scalars().all())

    async def get_chunks_by_document(self, document_id: str) -> List[Chunk]:
        """
        Get all chunks for a document.

        Args:
            document_id: Document ID

        Returns:
            List of Chunk objects
        """
        result = await session.execute(
            select(Chunk)
            .filter(Chunk.document_id == document_id)
            .order_by(Chunk.chunk_index)
        )
        return list(result.scalars().all())

    async def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        """
        Get a chunk by ID.

        Args:
            chunk_id: Chunk ID

        Returns:
            Chunk object or None if not found
        """
        result = await session.execute(
            select(Chunk).filter(Chunk.id == chunk_id)
        )
        return result.scalar_one_or_none()

    def store_embedding(self, chunk_id: str, embedding: List[float], model_name: str):
        """
        Store an embedding for a chunk.
        Note: This is a convenience method. The VectorStore handles embedding storage.

        Args:
            chunk_id: Chunk ID
            embedding: Embedding vector
            model_name: Model name used for embedding

        Note: This method is kept for interface compatibility but should be called
        through VectorStore instead.
        """
        logger.warning(
            "store_embedding should be called through VectorStore, not directly"
        )

    @transactional
    async def create_conversation(self, metadata: Dict = None) -> str:
        """
        Create a new conversation.

        Args:
            metadata: Optional conversation metadata

        Returns:
            Conversation ID
        """
        conversation_id = str(uuid.uuid4())

        conversation = Conversation(id=conversation_id, meta_data=metadata or {})

        session.add(conversation)
        logger.info(f"Created conversation {conversation_id}")
        return conversation_id

    async def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """
        Get a conversation by ID.

        Args:
            conversation_id: Conversation ID

        Returns:
            Conversation object or None if not found
        """
        result = await session.execute(
            select(Conversation).filter(Conversation.id == conversation_id)
        )
        return result.scalar_one_or_none()

    @transactional
    async def add_message(
        self, conversation_id: str, role: str, content: str, metadata: Dict = None
    ) -> str:
        """
        Add a message to a conversation.

        Args:
            conversation_id: Conversation ID
            role: Message role ('user', 'assistant', or 'system')
            content: Message content
            metadata: Optional message metadata

        Returns:
            Message ID
        """
        message_id = str(uuid.uuid4())

        message = Message(
            id=message_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            meta_data=metadata or {},
        )

        session.add(message)

        # Update conversation's updated_at timestamp
        conversation = await self.get_conversation(conversation_id)
        if conversation:
            conversation.updated_at = datetime.utcnow()

        return message_id

    async def get_conversation_messages(
        self, conversation_id: str, limit: Optional[int] = None
    ) -> List[Message]:
        """
        Retrieve messages for a conversation.

        Args:
            conversation_id: Conversation ID
            limit: Optional limit on number of messages (returns most recent)

        Returns:
            List of Message objects ordered by created_at
        """
        query = (
            select(Message)
            .filter(Message.conversation_id == conversation_id)
            .order_by(Message.created_at)
        )

        if limit:
            query = query.limit(limit)

        result = await session.execute(query)
        return list(result.scalars().all())

    async def document_exists(self, filename: str) -> bool:
        """
        Check if a document with the given filename already exists.

        Args:
            filename: Document filename

        Returns:
            True if document exists, False otherwise
        """
        result = await session.execute(
            select(Document).filter(Document.filename == filename)
        )
        return result.scalar_one_or_none() is not None
