"""Async OpenAI embedding generation with batching and exponential backoff."""

from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

from openai import APIError, AsyncOpenAI, RateLimitError

from doc_intelligence.exceptions import ConfigurationError, ValidationError

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Async service for generating single and batched text embeddings."""

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        openai_client: Optional[AsyncOpenAI] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: int = 3,
        batch_size: int = 100,
    ) -> None:
        self.model = model
        self._client = openai_client
        self._api_key = api_key
        self._base_url = base_url
        self.max_retries = max_retries
        self.batch_size = batch_size

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            if not self._api_key:
                raise ConfigurationError(
                    "OPENAI_API_KEY is required to generate embeddings"
                )
            kwargs = {"api_key": self._api_key}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = AsyncOpenAI(**kwargs)
        return self._client

    async def generate_embedding(
        self, text: str, model: Optional[str] = None
    ) -> List[float]:
        """Generate a single embedding vector."""
        if not text or not text.strip():
            raise ValidationError("Text cannot be empty")
        vectors = await self.generate_embeddings_batch([text], model=model)
        return vectors[0]

    async def generate_embeddings_batch(
        self, texts: List[str], model: Optional[str] = None
    ) -> List[List[float]]:
        """Generate embeddings in batches preserving input order."""
        if not texts:
            raise ValidationError("Texts list cannot be empty")

        valid_texts = [t.strip() for t in texts if t and t.strip()]
        if not valid_texts:
            raise ValidationError("No valid non-empty texts to embed")

        target_model = model or self.model
        client = self._get_client()
        all_vectors: List[List[float]] = []

        for start in range(0, len(valid_texts), self.batch_size):
            batch = valid_texts[start : start + self.batch_size]
            vectors = await self._embed_single_batch(client, batch, target_model)
            all_vectors.extend(vectors)

        return all_vectors

    async def _embed_single_batch(
        self, client: AsyncOpenAI, batch: List[str], model: str
    ) -> List[List[float]]:
        for attempt in range(self.max_retries):
            try:
                response = await client.embeddings.create(model=model, input=batch)
                by_index = {item.index: item.embedding for item in response.data}
                return [by_index[i] for i in range(len(batch))]
            except RateLimitError as exc:
                if attempt < self.max_retries - 1:
                    wait_seconds = 2**attempt
                    logger.warning(
                        "Embedding rate limit hit, retrying in %ds...", wait_seconds
                    )
                    await asyncio.sleep(wait_seconds)
                else:
                    logger.error(
                        "Embedding rate limit exceeded after %d attempts: %s",
                        self.max_retries,
                        exc,
                    )
                    raise
            except APIError as exc:
                logger.error("OpenAI embedding API error: %s", exc)
                raise
