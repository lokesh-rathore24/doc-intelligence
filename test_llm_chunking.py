"""
Test script to demonstrate LLM-based chunking.

This script shows how the ChunkingService now uses OpenAI's LLM
for intelligent document chunking instead of custom logic.
"""

import logging
import os

from dotenv import load_dotenv

from app.services.chunking_service import ChunkingService

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def test_llm_chunking():
    """Test LLM-based chunking with sample text."""

    # Check for API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY not found in environment variables")
        return

    # Sample text to chunk
    sample_text = """
# Introduction to API Integration

This document provides an overview of our API integration capabilities.
We support multiple platforms and services to help you integrate seamlessly
with your existing infrastructure.

## Authentication Methods

There are three main authentication methods available:

1. **OAuth 2.0**: The most secure method for user authentication. This requires
   setting up OAuth credentials in your account and implementing the OAuth flow.

2. **API Keys**: Simple and straightforward. Generate an API key from your dashboard
   and include it in your request headers.

3. **JWT Tokens**: Use JSON Web Tokens for stateless authentication. Perfect for
   microservices architectures.

## Getting Started

To begin integrating with our API, follow these steps:

- Create an account on our platform
- Generate your API credentials
- Review the API documentation
- Make your first test request
- Implement error handling

Each step is crucial for a successful integration. Take your time to understand
the authentication flow and security best practices.

## Best Practices

Always use HTTPS for all API requests. Never expose your API keys in client-side
code. Implement proper error handling and retry logic. Use rate limiting to avoid
overwhelming the API. Cache responses when appropriate to reduce API calls.

## Support

If you encounter any issues, our support team is available 24/7. You can reach us
through email, chat, or phone. We also provide extensive documentation and code
examples in multiple programming languages.
"""

    # Initialize chunking service with LLM-based chunking
    logger.info("Initializing ChunkingService with LLM-based chunking...")
    chunking_service = ChunkingService(
        chunk_size=500, chunk_overlap=100, min_chunk_size=100, api_key=api_key
    )

    # Chunk the text
    logger.info("Chunking sample text with LLM...")
    try:
        chunks = chunking_service.chunk_text(sample_text)

        logger.info(f"\nSuccessfully created {len(chunks)} chunks!")
        logger.info("\n" + "=" * 80)

        for i, chunk in enumerate(chunks, 1):
            logger.info(f"\n--- Chunk {i} ({len(chunk)} chars) ---")
            logger.info(chunk[:200] + "..." if len(chunk) > 200 else chunk)

        logger.info("\n" + "=" * 80)
        logger.info("\nChunking Statistics:")
        logger.info(f"  Total chunks: {len(chunks)}")
        logger.info(
            f"  Average chunk size: {sum(len(c) for c in chunks) / len(chunks):.1f} chars"
        )
        logger.info(f"  Min chunk size: {min(len(c) for c in chunks)} chars")
        logger.info(f"  Max chunk size: {max(len(c) for c in chunks)} chars")

    except Exception as e:
        logger.error(f"Error during chunking: {e}", exc_info=True)


if __name__ == "__main__":
    test_llm_chunking()
