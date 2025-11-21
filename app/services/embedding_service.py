import logging
import os
import time
from typing import List

from openai import APIError, OpenAI, RateLimitError

logger = logging.getLogger(__name__)


"""
Technical Design
- Embeddings are generated using the OpenAI API (text-embedding-3-small model).
- Embeddings are cached in memory for fast retrieval.
- Embeddings are stored in the database (sqlite3) as BLOB (pickled numpy arrays).
"""


class EmbeddingService:
    """Service for generating text embeddings using OpenAI API."""

    def __init__(self, model: str = "text-embedding-3-small", api_key: str = None):
        """
        Initialize the embedding service.

        Args:
            model: OpenAI embedding model to use (default: text-embedding-3-small)
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
        """
        self.model = model
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        self.client = OpenAI(api_key=api_key)

    def generate_embedding(self, text: str, max_retries: int = 3) -> List[float]:
        """
        Generate an embedding for a single text.

        Args:
            text: Text to embed
            max_retries: Maximum number of retry attempts

        Returns:
            List of floats representing the embedding vector

        Raises:
            ValueError: If text is empty
            APIError: If OpenAI API call fails after retries
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        for attempt in range(max_retries):
            try:
                response = self.client.embeddings.create(
                    model=self.model, input=text.strip()
                )
                return response.data[0].embedding
            except RateLimitError as e:
                if attempt < max_retries - 1:
                    wait_time = 2**attempt  # Exponential backoff
                    logger.warning(f"Rate limit hit, retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Rate limit error after {max_retries} attempts: {e}")
                    raise
            except APIError as e:
                logger.error(f"OpenAI API error: {e}")
                raise
            except Exception as e:
                logger.error(f"Unexpected error generating embedding: {e}")
                raise

    def generate_embeddings_batch(
        self, texts: List[str], max_retries: int = 3
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batch.

        Args:
            texts: List of texts to embed
            max_retries: Maximum number of retry attempts

        Returns:
            List of embedding vectors (one per input text)

        Raises:
            ValueError: If texts list is empty
            APIError: If OpenAI API call fails after retries
        """
        if not texts:
            raise ValueError("Texts list cannot be empty")

        # Filter out empty texts
        valid_texts = [t.strip() for t in texts if t and t.strip()]
        if not valid_texts:
            raise ValueError("No valid texts to embed")

        for attempt in range(max_retries):
            try:
                response = self.client.embeddings.create(
                    model=self.model, input=valid_texts
                )
                # Return embeddings in the same order as input
                embeddings_dict = {item.index: item.embedding for item in response.data}
                return [embeddings_dict[i] for i in range(len(valid_texts))]
            except RateLimitError as e:
                if attempt < max_retries - 1:
                    wait_time = 2**attempt  # Exponential backoff
                    logger.warning(f"Rate limit hit, retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Rate limit error after {max_retries} attempts: {e}")
                    raise
            except APIError as e:
                logger.error(f"OpenAI API error: {e}")
                raise
            except Exception as e:
                logger.error(f"Unexpected error generating embeddings: {e}")
                raise
