"""Provider registry and model-name resolution for multi-provider support."""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

from doc_intelligence.exceptions import ValidationError
from doc_intelligence.providers.base import BaseModelProvider

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS: Tuple[str, ...] = ("openai", "gemini", "anthropic")

DEFAULT_LLM_MODELS: Dict[str, str] = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-3.5-flash-lite",
    "anthropic": "claude-sonnet-4-20250514",
}

DEFAULT_EMBEDDING_MODELS: Dict[str, str] = {
    "openai": "text-embedding-3-small",
    "gemini": "gemini-embedding-001",
}

_OPENAI_REASONING_RE = re.compile(r"^(?:o1|o3|o4)(?:$|[-_])")


def infer_provider_from_model(model: Optional[str]) -> Optional[str]:
    """Infer provider name from common OpenAI, Gemini, or Anthropic model prefixes."""
    if not model:
        return None
    lower = model.strip().lower()
    if (
        lower.startswith("gemini-")
        or lower.startswith("models/gemini-")
        or lower.startswith("gemini-embedding-")
        or lower.startswith("text-embedding-004")
        or lower.startswith("models/text-embedding-004")
        or lower.startswith("embedding-001")
        or lower.startswith("models/embedding-001")
    ):
        return "gemini"
    if lower.startswith("claude-"):
        return "anthropic"
    if (
        lower.startswith("gpt-")
        or _OPENAI_REASONING_RE.match(lower) is not None
        or lower.startswith("text-embedding-3-")
        or lower.startswith("text-embedding-ada-")
    ):
        return "openai"
    return None


class ProviderRegistry:
    """Registry managing configured LLM and embedding providers."""

    def __init__(
        self,
        *,
        default_llm_provider: str = "openai",
        default_embedding_provider: str = "openai",
        default_llm_model: Optional[str] = None,
        default_embedding_model: Optional[str] = None,
    ) -> None:
        self.default_llm_provider = default_llm_provider.strip().lower()
        self.default_embedding_provider = default_embedding_provider.strip().lower()
        self.default_llm_model = default_llm_model
        self.default_embedding_model = default_embedding_model
        self._providers: Dict[str, BaseModelProvider] = {}

    def register(self, name: str, provider: BaseModelProvider) -> None:
        """Register a model provider instance under a canonical lowercase name."""
        key = name.strip().lower()
        if not key:
            raise ValidationError("Provider name cannot be empty")
        self._providers[key] = provider
        logger.debug("Registered model provider '%s'", key)

    def list_providers(self) -> List[str]:
        """Return sorted list of registered provider names."""
        return sorted(self._providers.keys())

    def get(self, name: str) -> BaseModelProvider:
        key = name.strip().lower()
        provider = self._providers.get(key)
        if provider is None:
            raise ValidationError(
                f"Unsupported model provider '{name}'. Registered: {sorted(self._providers.keys())}"
            )
        return provider

    def resolve_llm(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Resolve `(provider_name, model_name)` for chat / LLM chunking."""
        inferred = infer_provider_from_model(model)
        chosen_provider = (
            provider.strip().lower()
            if provider
            else (inferred or self.default_llm_provider)
        )
        backend = self.get(chosen_provider)

        if model:
            chosen_model = model
        elif (
            chosen_provider == self.default_llm_provider
            and self.default_llm_model
            and (
                infer_provider_from_model(self.default_llm_model)
                in (None, chosen_provider)
            )
        ):
            chosen_model = self.default_llm_model
        else:
            chosen_model = (
                getattr(backend, "default_llm_model", None)
                or DEFAULT_LLM_MODELS.get(chosen_provider)
            )
            if not chosen_model:
                raise ValidationError(
                    f"No default LLM model configured for provider '{chosen_provider}'; pass llm_model explicitly"
                )
        return chosen_provider, chosen_model

    def resolve_embedding(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Resolve `(provider_name, model_name)` for embeddings."""
        inferred = infer_provider_from_model(model)
        chosen_provider = (
            provider.strip().lower()
            if provider
            else (inferred or self.default_embedding_provider)
        )
        if chosen_provider == "anthropic":
            raise ValidationError(
                "Anthropic does not offer an embeddings API. Use 'openai', 'gemini', or a custom embedding provider."
            )
        backend = self.get(chosen_provider)

        if model:
            chosen_model = model
        elif (
            chosen_provider == self.default_embedding_provider
            and self.default_embedding_model
            and (
                infer_provider_from_model(self.default_embedding_model)
                in (None, chosen_provider)
            )
        ):
            chosen_model = self.default_embedding_model
        else:
            chosen_model = (
                getattr(backend, "default_embedding_model", None)
                or DEFAULT_EMBEDDING_MODELS.get(chosen_provider)
            )
            if not chosen_model:
                raise ValidationError(
                    f"No default embedding model configured for provider '{chosen_provider}'; pass embedding_model explicitly"
                )
        return chosen_provider, chosen_model

    async def close(self) -> None:
        """Close all registered provider clients without aborting on first failure."""
        for name, provider in self._providers.items():
            try:
                await provider.close()
            except Exception as exc:
                logger.warning("Failed closing provider '%s': %s", name, exc)
