import logging
from contextlib import asynccontextmanager

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.db.database import init_db
from app.middlewares.sql_middleware import SQLAlchemyMiddleware
from app.services.document_processor import DocumentProcessor

# Load environment variables from .env file
load_dotenv()


# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup
    logger.info("Initializing database...")
    await init_db()

    logger.info("Processing documents from sample_data folder...")
    await DocumentProcessor().process_sample_documents("./sample_data")

    yield

    # Shutdown (if needed)
    logger.info("Shutting down...")


app = FastAPI(
    title="Docsum RAG Pipeline API",
    description="API for the RAG Pipeline technical challenge",
    version="0.1.0",
    lifespan=lifespan,
)

# Add SQLAlchemy middleware first (before CORS)
app.add_middleware(SQLAlchemyMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api/v1", tags=["RAG"])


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
