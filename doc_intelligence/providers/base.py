"""Abstract base interface for LLM and embedding model providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator, Dict, List, Optional, Tuple


class BaseModelProvider(ABC):
    """Unified async interface for chat completions, streaming, and embeddings."""

    provider_name: str

    @abstractmethod
    async def embed(self, texts: List[str], model: str) -> List[List[float]]:
        """Generate embedding vectors for a non-empty batch of texts."""

    @abstractmethod
    async def chat_complete(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> Tuple[str, Dict[str, int]]:
        """Run a non-streaming chat completion and return `(content, usage_dict)`."""

    @abstractmethod
    async def chat_stream(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> AsyncIterator[Tuple[str, Optional[Dict[str, int]]]]:
        """Yield `(delta_text, usage_dict_or_none)` chunks during streaming."""

    async def close(self) -> None:
        """Release any owned network clients."""
        return None
