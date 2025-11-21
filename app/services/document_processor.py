"""PDF document processing pipeline: extraction, chunking, storage, and embedding generation."""

import logging
from pathlib import Path

from app.db.database import async_sessionmaker
from app.db.vector_store import VectorStore
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.storage_service import DocumentStorageService

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Extract text from a PDF file.

    Args:
        pdf_path: Path to PDF file

    Returns:
        Extracted text content

    Raises:
        ImportError: If neither pdfplumber nor PyPDF2 is installed
        Exception: If PDF extraction fails
    """
    try:
        import pdfplumber

        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"

        return text.strip()

    except ImportError:
        # Fallback to PyPDF2 if pdfplumber is not available
        try:
            import PyPDF2

            text = ""
            with open(pdf_path, "rb") as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"

            return text.strip()

        except ImportError:
            logger.error(
                "Neither pdfplumber nor PyPDF2 is installed. Please install one of them."
            )
            raise
    except Exception as e:
        logger.error(f"Error extracting text from PDF {pdf_path}: {e}")
        raise


async def process_sample_documents(sample_data_path: Path):
    """
    Process PDF documents from sample_data folder.

    Args:
        sample_data_path: Optional path to sample data directory.
                         If None, uses default location relative to project root.
    """
    try:
        sample_data_path = Path(sample_data_path)
        if not sample_data_path.exists():
            logger.warning(f"Sample data directory not found: {sample_data_path}")
            return

        async with async_sessionmaker() as db_session:
            from app.db.session import _session

            _session.set(db_session)

            try:
                # Initialize services (they'll use session from context)
                embedding_service = EmbeddingService()
                chunking_service = ChunkingService()
                storage_service = DocumentStorageService()
                vector_store = VectorStore(embedding_service)

                # Get all PDF files
                pdf_files = list(sample_data_path.glob("*.pdf"))

                if not pdf_files:
                    logger.warning(f"No PDF files found in {sample_data_path}")
                    return

                logger.info(f"Found {len(pdf_files)} PDF files to process")

                # Process each PDF
                for pdf_file in pdf_files:
                    filename = pdf_file.name

                    # Check if document already processed
                    if await storage_service.document_exists(filename):
                        logger.info(
                            f"Document {filename} already processed, skipping..."
                        )
                        continue

                    try:
                        logger.info(f"Processing {filename}...")

                        # Extract text from PDF
                        text = extract_text_from_pdf(pdf_file)

                        if not text or not text.strip():
                            logger.warning(
                                f"No text extracted from {filename}, skipping..."
                            )
                            continue

                        # Chunk the document
                        chunks_data = chunking_service.chunk_document(
                            text, metadata={"source_file": filename}
                        )

                        if not chunks_data:
                            logger.warning(
                                f"No chunks created for {filename}, skipping..."
                            )
                            continue

                        # Store document and chunks
                        document_id = await storage_service.store_document(
                            filename=filename,
                            file_path=str(pdf_file),
                            chunks=chunks_data,
                        )

                        # Generate embeddings for chunks
                        logger.info(
                            f"Generating embeddings for {len(chunks_data)} chunks..."
                        )
                        chunk_objects = await storage_service.get_chunks_by_document(
                            document_id
                        )

                        for chunk_obj, chunk_data in zip(chunk_objects, chunks_data):
                            try:
                                # Generate embedding
                                embedding = embedding_service.generate_embedding(
                                    chunk_data["text"]
                                )

                                # Store embedding
                                await vector_store.add_embedding(
                                    chunk_id=chunk_obj.id,
                                    embedding=embedding,
                                    model_name=embedding_service.model,
                                )
                            except Exception as e:
                                logger.error(
                                    f"Error generating embedding for chunk {chunk_obj.id}: {e}"
                                )
                                continue

                        logger.info(
                            f"Successfully processed {filename} with {len(chunks_data)} chunks"
                        )

                    except Exception as e:
                        logger.error(f"Error processing {filename}: {e}", exc_info=True)
                        continue

                # Clear vector store cache to reload with new embeddings
                vector_store.clear_cache()
                logger.info("Document processing completed")

                # Commit all changes
                await db_session.commit()
            except Exception as e:
                logger.error(f"Error in document processing: {e}", exc_info=True)
                await db_session.rollback()
                raise

    except Exception as e:
        logger.error(f"Error in document processing: {e}", exc_info=True)
