import logging
import uuid
from datetime import datetime
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.db.models import Chunk, Conversation, Document, Message

logger = logging.getLogger(__name__)


class DocumentStorageService:
    """Service for storing and retrieving documents and chunks."""

    def __init__(self, db: Session):
        """
        Initialize the document storage service.

        Args:
            db: Database session
        """
        self.db = db

    def store_document(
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

        self.db.add(document)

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
            self.db.add(chunk)

        try:
            self.db.commit()
            logger.info(f"Stored document {filename} with {len(chunks)} chunks")
            return document_id
        except Exception as e:
            self.db.rollback()
            logger.error(f"Error storing document {filename}: {e}")
            raise

    def get_document(self, document_id: str) -> Optional[Document]:
        """
        Retrieve a document by ID.

        Args:
            document_id: Document ID

        Returns:
            Document object or None if not found
        """
        return self.db.query(Document).filter(Document.id == document_id).first()

    def get_all_documents(self) -> List[Document]:
        """
        Retrieve all documents.

        Returns:
            List of Document objects
        """
        return self.db.query(Document).all()

    def get_chunks_by_document(self, document_id: str) -> List[Chunk]:
        """
        Get all chunks for a document.

        Args:
            document_id: Document ID

        Returns:
            List of Chunk objects
        """
        return (
            self.db.query(Chunk)
            .filter(Chunk.document_id == document_id)
            .order_by(Chunk.chunk_index)
            .all()
        )

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        """
        Get a chunk by ID.

        Args:
            chunk_id: Chunk ID

        Returns:
            Chunk object or None if not found
        """
        return self.db.query(Chunk).filter(Chunk.id == chunk_id).first()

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

    def create_conversation(self, metadata: Dict = None) -> str:
        """
        Create a new conversation.

        Args:
            metadata: Optional conversation metadata

        Returns:
            Conversation ID
        """
        conversation_id = str(uuid.uuid4())

        conversation = Conversation(id=conversation_id, meta_data=metadata or {})

        self.db.add(conversation)
        try:
            self.db.commit()
            logger.info(f"Created conversation {conversation_id}")
            return conversation_id
        except Exception as e:
            self.db.rollback()
            logger.error(f"Error creating conversation: {e}")
            raise

    def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """
        Get a conversation by ID.

        Args:
            conversation_id: Conversation ID

        Returns:
            Conversation object or None if not found
        """
        return (
            self.db.query(Conversation)
            .filter(Conversation.id == conversation_id)
            .first()
        )

    def add_message(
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

        self.db.add(message)

        # Update conversation's updated_at timestamp
        conversation = self.get_conversation(conversation_id)
        if conversation:
            conversation.updated_at = datetime.utcnow()

        try:
            self.db.commit()
            return message_id
        except Exception as e:
            self.db.rollback()
            logger.error(f"Error adding message to conversation {conversation_id}: {e}")
            raise

    def get_conversation_messages(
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
            self.db.query(Message)
            .filter(Message.conversation_id == conversation_id)
            .order_by(Message.created_at)
        )

        if limit:
            # Get most recent N messages
            return query.limit(limit).all()

        return query.all()

    def document_exists(self, filename: str) -> bool:
        """
        Check if a document with the given filename already exists.

        Args:
            filename: Document filename

        Returns:
            True if document exists, False otherwise
        """
        return (
            self.db.query(Document).filter(Document.filename == filename).first()
            is not None
        )
