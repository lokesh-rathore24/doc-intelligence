"""
Standalone script demonstrating Document Intelligence chunking (recursive and LLM-based).
"""

from __future__ import annotations

import asyncio
import logging
import os

from dotenv import load_dotenv

from doc_intelligence.ingestion.chunking import Chunker

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


async def main() -> None:
    sample_text = """
# Introduction to API Integration

This document provides an overview of our API integration capabilities.

## Authentication Methods

1. **OAuth 2.0**: Recommended for delegated access.
2. **API Keys**: Include in request headers.

## Best Practices

Always use HTTPS and rotate credentials periodically.
""".strip()

    api_key = os.getenv("OPENAI_API_KEY")
    strategy = "llm" if api_key else "recursive"
    logger.info("Running chunker demo with strategy=%s", strategy)

    chunker = Chunker(
        chunk_size=300,
        chunk_overlap=50,
        min_chunk_size=50,
        strategy=strategy,
        api_key=api_key,
    )
    chunks = await chunker.chunk_document(
        sample_text, metadata={"source_file": "demo.md", "file_type": "md"}
    )
    logger.info("Created %d chunk(s)", len(chunks))
    for i, item in enumerate(chunks, 1):
        logger.info("Chunk %d (%d chars): %s", i, len(item["text"]), item["text"][:120])


if __name__ == "__main__":
    asyncio.run(main())
