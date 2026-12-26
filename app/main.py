"""FastAPI application entrypoint wrapping the Document Intelligence library."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from doc_intelligence import (
    AsyncDocIntelligence,
    DocIntelligenceConfig,
    configure_logging,
    redact_database_url,
)

if os.getenv("DOC_INTEL_DISABLE_DOTENV", "").lower() not in ("1", "true", "yes"):
    load_dotenv()

configure_logging(configure_root=True)
logger = logging.getLogger(__name__)


async def _seed_sample_kb_if_enabled(client: AsyncDocIntelligence) -> None:
    """Optionally ingest ./sample_data into a sample KB when LOAD_SAMPLE_DATA=true."""
    if os.getenv("LOAD_SAMPLE_DATA", "false").lower() not in ("1", "true", "yes"):
        return

    sample_dir = Path("./sample_data")
    if not sample_dir.exists():
        logger.warning("LOAD_SAMPLE_DATA=true but ./sample_data does not exist")
        return

    kb_name = os.getenv("SAMPLE_KB_NAME", "Sample Knowledge Base")
    existing = await client.get_knowledge_base_by_name(kb_name)
    if existing is None:
        kb = await client.create_knowledge_base(
            kb_name,
            description="Sample documentation seeded on startup",
        )
        logger.info("Created sample KB '%s' (%s), ingesting documents...", kb.name, kb.id)
        await client.ingest_directory(kb.id, sample_dir)
    else:
        logger.info("Sample KB '%s' already exists, skipping seeding", kb_name)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and tear down the shared AsyncDocIntelligence instance."""
    config = DocIntelligenceConfig.from_env()
    configure_logging(
        level=config.log_level,
        log_format=config.log_format,
        configure_root=True,
    )
    client = AsyncDocIntelligence(config)
    await client.initialize()
    app.state.doc_intel = client
    logger.info(
        "Document Intelligence API initialized (db=%s)",
        redact_database_url(config.database_url),
    )

    try:
        await _seed_sample_kb_if_enabled(client)
        yield
    finally:
        logger.info("Shutting down Document Intelligence API...")
        await client.close()


app = FastAPI(
    title="Document Intelligence API",
    description="API for creating knowledge bases, uploading documents, and chatting over knowledge with AI.",
    version="0.2.0",
    lifespan=lifespan,
)

def _cors_settings() -> tuple[list[str], bool]:
    raw = os.getenv("DOC_INTEL_CORS_ORIGINS", "*").strip()
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    if not origins or "*" in origins:
        return ["*"], False
    allow_creds = os.getenv("DOC_INTEL_CORS_ALLOW_CREDENTIALS", "true").lower() in (
        "1",
        "true",
        "yes",
    )
    return origins, allow_creds


_cors_origins, _cors_credentials = _cors_settings()

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1", tags=["Document Intelligence"])


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "version": app.version}


@app.get("/")
async def root():
    """API root with documentation pointer."""
    return {
        "message": "Welcome to the Document Intelligence API",
        "version": app.version,
        "docs_url": "/docs",
    }


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
