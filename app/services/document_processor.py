"""Document processing pipeline: extraction, chunking, storage, and embedding generation for PDF and Markdown files."""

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

    def extract_text(self, file_path: Path) -> str:
        """
        Extract text from a document file (supports PDF and Markdown).

        Args:
            file_path: Path to the document file

        Returns:
            Extracted text content

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file type is not supported
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        file_extension = file_path.suffix.lower()

        if file_extension == ".pdf":
            return self.extract_text_from_pdf(file_path)
        elif file_extension in [".md", ".markdown"]:
            return self.extract_text_from_markdown(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")

    def extract_text_from_markdown(self, md_path: Path) -> str:
        """
        Extract text from Markdown file.

        Args:
            md_path: Path to the markdown file

        Returns:
            Raw text content from markdown file
        """
        if not md_path.exists():
            raise FileNotFoundError(f"Markdown file not found: {md_path}")

        try:
            with open(md_path, encoding="utf-8") as f:
                text = f.read()

            if not text or not text.strip():
                raise ValueError(f"No text found in markdown file: {md_path}")

            logger.info(
                f"Successfully extracted {len(text)} characters from {md_path.name}"
            )
            return text

        except UnicodeDecodeError:
            # Try with a different encoding if UTF-8 fails
            try:
                with open(md_path, encoding="latin-1") as f:
                    text = f.read()
                logger.warning(f"Used latin-1 encoding for {md_path.name}")
                return text
            except Exception as e:
                logger.error(f"Failed to read markdown file {md_path}: {e}")
                raise
        except Exception as e:
            logger.error(f"Error extracting text from {md_path}: {e}")
            raise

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
        """Process documents (PDF and Markdown) from sample_data folder."""
        sample_data_path = Path(sample_data_path)
        if not sample_data_path.exists():
            logger.warning(f"Sample data directory not found: {sample_data_path}")
            return

        # Collect all supported file types
        pdf_files = list(sample_data_path.glob("*.pdf"))
        md_files = list(sample_data_path.glob("*.md"))
        markdown_files = list(sample_data_path.glob("*.markdown"))

        all_files = pdf_files + md_files + markdown_files

        if not all_files:
            logger.warning(
                f"No supported files (PDF, MD, Markdown) found in {sample_data_path}"
            )
            return

        logger.info(
            f"Found {len(all_files)} files to process ({len(pdf_files)} PDFs, {len(md_files + markdown_files)} Markdown)"
        )

        async with async_sessionmaker() as db_session:
            from app.db.session import _session

            _session.set(db_session)
            try:
                processed_count = 0
                for file_path in all_files:
                    if await self._process_single_document(file_path):
                        processed_count += 1

                self.vector_store.clear_cache()
                await db_session.commit()

                logger.info(
                    f"Processing completed: {processed_count}/{len(all_files)} documents processed"
                )

            except Exception as e:
                logger.error(f"Error in document processing: {e}", exc_info=True)
                await db_session.rollback()
                raise

    async def _process_single_document(self, file_path: Path) -> bool:
        """Process a single document (PDF or Markdown). Returns True if successful."""
        filename = file_path.name

        # Skip if already processed
        if await self.storage_service.document_exists(filename):
            logger.info(f"Document {filename} already processed, skipping...")
            return False

        try:
            logger.info(f"Processing {filename}...")

            # Extract and validate text (works for both PDF and Markdown)
            text = self.extract_text(file_path)
            if not text or not text.strip():
                logger.warning(f"No text extracted from {filename}, skipping...")
                return False

            # Determine file type for metadata
            file_type = file_path.suffix.lower()[1:]  # Remove the dot

            # Create chunks
            chunks_data = self.chunking_service.chunk_document(
                text, metadata={"source_file": filename, "file_type": file_type}
            )
            if not chunks_data:
                logger.warning(f"No chunks created for {filename}, skipping...")
                return False

            # Store document and chunks
            document_id = await self.storage_service.store_document(
                filename=filename,
                file_path=str(file_path),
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
