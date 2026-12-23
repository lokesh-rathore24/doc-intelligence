"""OpenAI model provider for chat completions, streaming, and embeddings."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

from openai import APIError, AsyncOpenAI, RateLimitError

from doc_intelligence.exceptions import ConfigurationError, ProviderError
from doc_intelligence.providers.base import BaseModelProvider

logger = logging.getLogger(__name__)


class OpenAIProvider(BaseModelProvider):
    """AsyncOpenAI-backed provider supporting OpenAI and OpenAI-compatible endpoints."""

    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        api_key_resolver: Optional[Callable[[], Optional[str]]] = None,
        base_url: Optional[str] = None,
        client: Optional[AsyncOpenAI] = None,
        max_retries: int = 3,
    ) -> None:
        self._api_key = api_key
        self._api_key_resolver = api_key_resolver
        self._base_url = base_url
        self._client = client
        self._owns_client = client is None
        self.max_retries = max_retries

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            resolved_key = self._api_key or (
                self._api_key_resolver() if self._api_key_resolver else None
            )
            if not resolved_key:
                raise ConfigurationError(
                    "OPENAI_API_KEY is required when using provider='openai'"
                )
            kwargs: Dict[str, Any] = {"api_key": resolved_key}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = AsyncOpenAI(**kwargs)
        return self._client

    async def embed(self, texts: List[str], model: str) -> List[List[float]]:
        client = self._get_client()
        for attempt in range(self.max_retries):
            try:
                response = await client.embeddings.create(model=model, input=texts)
                by_index = {item.index: item.embedding for item in response.data}
                logger.debug(
                    "OpenAI generated %d embedding(s) with model=%s",
                    len(texts),
                    model,
                )
                return [by_index[i] for i in range(len(texts))]
            except RateLimitError as exc:
                if attempt < self.max_retries - 1:
                    wait_seconds = 2**attempt
                    logger.warning(
                        "OpenAI embedding rate limit hit, retrying in %ds...",
                        wait_seconds,
                    )
                    await asyncio.sleep(wait_seconds)
                else:
                    raise ProviderError(
                        f"OpenAI embedding rate limit exceeded: {exc}"
                    ) from exc
            except APIError as exc:
                raise ProviderError(f"OpenAI embedding API error: {exc}") from exc
        raise ProviderError("OpenAI embedding failed after retries")

    async def chat_complete(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> Tuple[str, Dict[str, int]]:
        client = self._get_client()
        for attempt in range(self.max_retries):
            try:
                kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                }
                if max_tokens is not None:
                    kwargs["max_tokens"] = max_tokens
                if json_mode and ("gpt-4" in model or "gpt-3.5" in model or "gpt-4o" in model):
                    kwargs["response_format"] = {"type": "json_object"}

                response = await client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content or ""
                usage: Dict[str, int] = {}
                if response.usage is not None:
                    usage = {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens,
                    }
                return content, usage
            except RateLimitError as exc:
                if attempt < self.max_retries - 1:
                    wait_seconds = 2**attempt
                    logger.warning(
                        "OpenAI chat rate limit hit (model=%s), retrying in %ds...",
                        model,
                        wait_seconds,
                    )
                    await asyncio.sleep(wait_seconds)
                else:
                    logger.error(
                        "OpenAI chat rate limit exceeded (model=%s): %s", model, exc
                    )
                    raise ProviderError(
                        f"OpenAI chat rate limit exceeded: {exc}"
                    ) from exc
            except APIError as exc:
                logger.error("OpenAI chat API error (model=%s): %s", model, exc)
                raise ProviderError(f"OpenAI chat API error: {exc}") from exc
        raise ProviderError("OpenAI chat completion failed after retries")

    async def chat_stream(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> AsyncIterator[Tuple[str, Optional[Dict[str, int]]]]:
        client = self._get_client()
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        if not self._base_url:
            kwargs["stream_options"] = {"include_usage": True}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        try:
            stream = await client.chat.completions.create(**kwargs)
            async for chunk in stream:
                usage: Optional[Dict[str, int]] = None
                if getattr(chunk, "usage", None) is not None:
                    usage = {
                        "prompt_tokens": chunk.usage.prompt_tokens,
                        "completion_tokens": chunk.usage.completion_tokens,
                        "total_tokens": chunk.usage.total_tokens,
                    }
                delta = ""
                if chunk.choices:
                    delta = chunk.choices[0].delta.content or ""
                if delta or usage is not None:
                    yield delta, usage
        except APIError as exc:
            raise ProviderError(f"OpenAI streaming API error: {exc}") from exc

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            close_fn = getattr(self._client, "close", None)
            if close_fn is not None:
                res = close_fn()
                if asyncio.iscoroutine(res):
                    await res
