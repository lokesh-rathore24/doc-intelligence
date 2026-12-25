"""Model provider abstractions and OpenAI / Gemini / Anthropic implementations."""

from doc_intelligence.providers.anthropic_provider import AnthropicProvider
from doc_intelligence.providers.base import BaseModelProvider
from doc_intelligence.providers.gemini_provider import GeminiProvider
from doc_intelligence.providers.openai_provider import OpenAIProvider
from doc_intelligence.providers.registry import (
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_LLM_MODELS,
    SUPPORTED_PROVIDERS,
    ProviderRegistry,
    infer_provider_from_model,
)

__all__ = [
    "AnthropicProvider",
    "BaseModelProvider",
    "DEFAULT_EMBEDDING_MODELS",
    "DEFAULT_LLM_MODELS",
    "GeminiProvider",
    "OpenAIProvider",
    "ProviderRegistry",
    "SUPPORTED_PROVIDERS",
    "infer_provider_from_model",
]
