"""Service for storing and retrieving documents and their text chunks from the database."""

import logging
import uuid
from typing import Dict, List, Optional

from sqlalchemy import select

from app.db.models import Chunk, Document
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
        result = await session.execute(select(Chunk).filter(Chunk.id == chunk_id))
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

    async def get_documents_list(self) -> Dict:
        """
        Get all documents formatted for API response.

        Returns:
            Dictionary with total count and list of formatted documents
        """
        documents = await self.get_all_documents()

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

    async def get_document_details(self, document_id: str) -> Dict:
        """
        Get document details formatted for API response.

        Args:
            document_id: Document ID

        Returns:
            Dictionary with document metadata and chunk count

        Raises:
            ValueError: If document not found
        """
        document = await self.get_document(document_id)
        if not document:
            raise ValueError(f"Document {document_id} not found")

        chunks = await self.get_chunks_by_document(document_id)

        return {
            "id": document.id,
            "filename": document.filename,
            "file_path": document.file_path,
            "uploaded_at": document.uploaded_at,
            "metadata": document.meta_data or {},
            "chunk_count": len(chunks),
        }
