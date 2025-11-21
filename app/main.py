import os
import logging
from pathlib import Path
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from app.api.routes import router
from app.db.database import init_db, get_db
from app.services.embedding_service import EmbeddingService
from app.services.chunking_service import ChunkingService
from app.services.storage_service import DocumentStorageService
from app.db.vector_store import VectorStore

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup
    logger.info("Initializing database...")
    init_db()
    
    logger.info("Processing documents from sample_data folder...")
    process_sample_documents()
    
    yield
    
    # Shutdown (if needed)
    logger.info("Shutting down...")


app = FastAPI(
    title="Docsum RAG Pipeline API",
    description="API for the RAG Pipeline technical challenge",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api/v1", tags=["RAG"])


def process_sample_documents():
    """Process PDF documents from sample_data folder on startup."""
    try:
        sample_data_path = Path(__file__).parent.parent / "sample_data"
        
        if not sample_data_path.exists():
            logger.warning(f"Sample data directory not found: {sample_data_path}")
            return

        # Get database session
        db = next(get_db())
        
        # Initialize services
        embedding_service = EmbeddingService()
        chunking_service = ChunkingService()
        storage_service = DocumentStorageService(db)
        vector_store = VectorStore(db, embedding_service)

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
            if storage_service.document_exists(filename):
                logger.info(f"Document {filename} already processed, skipping...")
                continue

            try:
                logger.info(f"Processing {filename}...")
                
                # Extract text from PDF
                text = extract_text_from_pdf(pdf_file)
                
                if not text or not text.strip():
                    logger.warning(f"No text extracted from {filename}, skipping...")
                    continue

                # Chunk the document
                chunks_data = chunking_service.chunk_document(
                    text,
                    metadata={"source_file": filename}
                )

                if not chunks_data:
                    logger.warning(f"No chunks created for {filename}, skipping...")
                    continue

                # Store document and chunks
                document_id = storage_service.store_document(
                    filename=filename,
                    file_path=str(pdf_file),
                    chunks=chunks_data
                )

                # Generate embeddings for chunks
                logger.info(f"Generating embeddings for {len(chunks_data)} chunks...")
                chunk_objects = storage_service.get_chunks_by_document(document_id)
                
                for chunk_obj, chunk_data in zip(chunk_objects, chunks_data):
                    try:
                        # Generate embedding
                        embedding = embedding_service.generate_embedding(chunk_data["text"])
                        
                        # Store embedding
                        vector_store.add_embedding(
                            chunk_id=chunk_obj.id,
                            embedding=embedding,
                            model_name=embedding_service.model
                        )
                    except Exception as e:
                        logger.error(f"Error generating embedding for chunk {chunk_obj.id}: {e}")
                        continue

                logger.info(f"Successfully processed {filename} with {len(chunks_data)} chunks")

            except Exception as e:
                logger.error(f"Error processing {filename}: {e}", exc_info=True)
                continue

        # Clear vector store cache to reload with new embeddings
        vector_store.clear_cache()
        logger.info("Document processing completed")

    except Exception as e:
        logger.error(f"Error in document processing: {e}", exc_info=True)


def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Extract text from a PDF file.

    Args:
        pdf_path: Path to PDF file

    Returns:
        Extracted text content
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
            logger.error("Neither pdfplumber nor PyPDF2 is installed. Please install one of them.")
            raise
    except Exception as e:
        logger.error(f"Error extracting text from PDF {pdf_path}: {e}")
        raise


@app.get("/health")
async def health_check():
    """Health check endpoint to verify the API is running."""
    return {"status": "ok", "version": app.version}


@app.get("/")
async def root():
    """Redirect to the API documentation."""
    return {"message": "Welcome to the RAG Pipeline API", "docs_url": "/docs"}


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
