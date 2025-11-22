"""PDF document processing pipeline: extraction, chunking, storage, and embedding generation."""

import logging
from pathlib import Path

import pdfplumber
import PyPDF2

from app.db.database import async_sessionmaker
from app.db.vector_store import VectorStore
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.storage_service import DocumentStorageService

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Document processing pipeline with integrated services."""

    def __init__(self):
        """Initialize document processor with required services."""
        self.embedding_service = EmbeddingService()
        self.chunking_service = ChunkingService()
        self.storage_service = DocumentStorageService()
        self.vector_store = VectorStore(self.embedding_service)

    def extract_text_from_pdf(self, pdf_path: Path) -> str:
        """Extract text from PDF using pdfplumber with PyPDF2 fallback."""
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        try:
            return self._extract_with_pdfplumber(pdf_path)
        except Exception as e:
            logger.warning(f"pdfplumber extraction failed for {pdf_path}: {e}")
            logger.info("Trying PyPDF2 fallback")
            try:
                return self._extract_with_pypdf2(pdf_path)
            except Exception as e:
                logger.error(f"PyPDF2 extraction failed for {pdf_path}: {e}")
                raise e

    def _extract_with_pdfplumber(self, pdf_path: Path) -> str:
        """Extract text using pdfplumber."""
        text_parts = []

        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                try:
                    page_text = page.extract_text()
                    if page_text and page_text.strip():
                        text_parts.append(page_text.strip())
                except Exception as e:
                    logger.warning(
                        f"Failed to extract page {page_num} from {pdf_path}: {e}"
                    )
                    continue

        if not text_parts:
            raise ValueError(f"No text extracted from PDF: {pdf_path}")

        return "\n\n".join(text_parts)

    def _extract_with_pypdf2(self, pdf_path: Path) -> str:
        """Extract text using PyPDF2 as fallback."""
        text_parts = []

        with open(pdf_path, "rb") as file:
            pdf_reader = PyPDF2.PdfReader(file)

            for page_num, page in enumerate(pdf_reader.pages, 1):
                try:
                    page_text = page.extract_text()
                    if page_text and page_text.strip():
                        text_parts.append(page_text.strip())
                except Exception as e:
                    logger.warning(
                        f"Failed to extract page {page_num} from {pdf_path}: {e}"
                    )
                    continue

        if not text_parts:
            raise ValueError(f"No text extracted from PDF: {pdf_path}")

        return "\n\n".join(text_parts)

    async def process_sample_documents(self, sample_data_path: Path):
        """Process PDF documents from sample_data folder."""
        sample_data_path = Path(sample_data_path)
        if not sample_data_path.exists():
            logger.warning(f"Sample data directory not found: {sample_data_path}")
            return

        pdf_files = list(sample_data_path.glob("*.pdf"))
        if not pdf_files:
            logger.warning(f"No PDF files found in {sample_data_path}")
            return

        logger.info(f"Found {len(pdf_files)} PDF files to process")

        async with async_sessionmaker() as db_session:
            from app.db.session import _session

            _session.set(db_session)
            try:
                processed_count = 0
                for pdf_file in pdf_files:
                    if await self._process_single_document(pdf_file):
                        processed_count += 1

                self.vector_store.clear_cache()
                await db_session.commit()

                logger.info(
                    f"Processing completed: {processed_count}/{len(pdf_files)} documents processed"
                )

            except Exception as e:
                logger.error(f"Error in document processing: {e}", exc_info=True)
                await db_session.rollback()
                raise

    async def _process_single_document(self, pdf_file: Path) -> bool:
        """Process a single PDF document. Returns True if successful."""
        filename = pdf_file.name

        # Skip if already processed
        if await self.storage_service.document_exists(filename):
            logger.info(f"Document {filename} already processed, skipping...")
            return False

        try:
            logger.info(f"Processing {filename}...")

            # Extract and validate text
            text = self.extract_text_from_pdf(pdf_file)
            if not text or not text.strip():
                logger.warning(f"No text extracted from {filename}, skipping...")
                return False

            # Create chunks
            chunks_data = self.chunking_service.chunk_document(
                text, metadata={"source_file": filename}
            )
            if not chunks_data:
                logger.warning(f"No chunks created for {filename}, skipping...")
                return False

            # Store document and chunks
            document_id = await self.storage_service.store_document(
                filename=filename,
                file_path=str(pdf_file),
                chunks=chunks_data,
            )

            # Generate and store embeddings
            await self._generate_embeddings(document_id, chunks_data)

            logger.info(
                f"Successfully processed {filename} with {len(chunks_data)} chunks"
            )
            return True

        except Exception as e:
            logger.error(f"Error processing {filename}: {e}", exc_info=True)
            return False

    async def _generate_embeddings(self, document_id: int, chunks_data: list):
        """Generate and store embeddings for document chunks."""
        logger.info(f"Generating embeddings for {len(chunks_data)} chunks...")

        chunk_objects = await self.storage_service.get_chunks_by_document(document_id)

        for chunk_obj, chunk_data in zip(chunk_objects, chunks_data):
            try:
                embedding = self.embedding_service.generate_embedding(
                    chunk_data["text"]
                )
                await self.vector_store.add_embedding(
                    chunk_id=chunk_obj.id,
                    embedding=embedding,
                    model_name=self.embedding_service.model,
                )
            except Exception as e:
                logger.error(
                    f"Error generating embedding for chunk {chunk_obj.id}: {e}"
                )
                continue
