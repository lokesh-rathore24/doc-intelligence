"""Abstract base interface for LLM and embedding model providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple


class BaseModelProvider(ABC):
    """Unified async interface for chat completions, streaming, embeddings, tools, and vision."""

    provider_name: str
    supports_vision: bool = False
    supports_tools: bool = False
    max_embed_batch_size: Optional[int] = None
    default_llm_model: Optional[str] = None
    default_embedding_model: Optional[str] = None

    @abstractmethod
    async def embed(
        self,
        texts: List[str],
        model: str,
        *,
        dimensions: Optional[int] = None,
    ) -> List[List[float]]:
        """Generate embedding vectors for a non-empty batch of texts."""

    @abstractmethod
    async def chat_complete(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        response_schema: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, int]]:
        """Run a non-streaming chat completion and return `(content, usage_dict)`."""

    @abstractmethod
    async def chat_stream(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> AsyncIterator[Tuple[str, Optional[Dict[str, int]]]]:
        """Yield `(delta_text, usage_dict_or_none)` chunks during streaming."""

    async def chat_complete_with_tools(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Run a tool-capable completion returning a normalized dict:
        `{"content": str, "tool_calls": [{"id": str, "name": str, "arguments": dict}], "usage": dict}`.
        """
        content, usage = await self.chat_complete(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return {"content": content, "tool_calls": [], "usage": usage}

    async def describe_images(
        self,
        *,
        model: str,
        prompt: str,
        images: List[Tuple[bytes, str]],
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, Dict[str, int]]:
        """Extract text/descriptions from image `(raw_bytes, mime_type)` inputs."""
        raise NotImplementedError(
            f"Provider '{getattr(self, 'provider_name', type(self).__name__)}' "
            "does not support multimodal vision extraction"
        )

    async def close(self) -> None:
        """Release any owned network clients."""
        return None
