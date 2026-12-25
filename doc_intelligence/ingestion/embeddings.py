"""Async embedding generation across OpenAI and Gemini providers."""

from __future__ import annotations

import logging
from typing import List, Optional

from openai import AsyncOpenAI

from doc_intelligence.exceptions import ValidationError
from doc_intelligence.providers.openai_provider import OpenAIProvider
from doc_intelligence.providers.registry import ProviderRegistry

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Async service for generating single and batched text embeddings via providers."""

    def __init__(
        self,
        *,
        provider: str = "openai",
        model: str = "text-embedding-3-small",
        provider_registry: Optional[ProviderRegistry] = None,
        openai_client: Optional[AsyncOpenAI] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: int = 3,
        batch_size: int = 100,
    ) -> None:
        self.provider = provider
        self.model = model
        self._provider_registry = provider_registry
        self._fallback_openai = (
            OpenAIProvider(
                api_key=api_key,
                base_url=base_url,
                client=openai_client,
                max_retries=max_retries,
            )
            if provider_registry is None
            else None
        )
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.batch_size = batch_size

    async def generate_embedding(
        self,
        text: str,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        dimensions: Optional[int] = None,
    ) -> List[float]:
        """Generate a single embedding vector."""
        if not text or not text.strip():
            raise ValidationError("Text cannot be empty")
        vectors = await self.generate_embeddings_batch(
            [text], model=model, provider=provider, dimensions=dimensions
        )
        return vectors[0]

    async def generate_embeddings_batch(
        self,
        texts: List[str],
        model: Optional[str] = None,
        provider: Optional[str] = None,
        dimensions: Optional[int] = None,
    ) -> List[List[float]]:
        """Generate embeddings in batches preserving input order."""
        if not texts:
            raise ValidationError("Texts list cannot be empty")

        if any(not t or not t.strip() for t in texts):
            raise ValidationError("All items in texts must be non-empty strings")
        valid_texts = [t.strip() for t in texts]

        if self._provider_registry is not None:
            pname, target_model = self._provider_registry.resolve_embedding(
                provider=provider or self.provider, model=model or self.model
            )
            backend = self._provider_registry.get(pname)
        else:
            pname = (provider or self.provider).strip().lower()
            if pname != "openai":
                raise ValidationError(
                    f"Embedding provider '{pname}' requires a ProviderRegistry"
                )
            target_model = model or self.model
            if not target_model:
                raise ValidationError("Embedding model must be specified")
            backend = self._fallback_openai

        logger.debug(
            "Generating embeddings for %d text(s) (provider=%s, model=%s, batch_size=%d)",
            len(valid_texts),
            pname,
            target_model,
            self.batch_size,
        )
        all_vectors: List[List[float]] = []
        for start in range(0, len(valid_texts), self.batch_size):
            batch = valid_texts[start : start + self.batch_size]
            all_vectors.extend(
                await backend.embed(batch, model=target_model, dimensions=dimensions)
            )

        return all_vectors
