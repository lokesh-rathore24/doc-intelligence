"""OpenAI model provider for chat completions, streaming, embeddings, tools, and vision."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import re
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

from doc_intelligence.exceptions import ConfigurationError, ProviderError
from doc_intelligence.providers.base import BaseModelProvider

logger = logging.getLogger(__name__)


def _is_reasoning_model(model: str) -> bool:
    lower = model.strip().lower()
    return lower.startswith(("o1", "o3", "o4", "gpt-5"))


class OpenAIProvider(BaseModelProvider):
    """AsyncOpenAI-backed provider supporting OpenAI and OpenAI-compatible endpoints."""

    provider_name = "openai"
    supports_vision = True
    supports_tools = True
    default_llm_model = "gpt-4o-mini"
    default_embedding_model = "text-embedding-3-small"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        api_key_resolver: Optional[Callable[[], Optional[str]]] = None,
        base_url: Optional[str] = None,
        client: Optional[AsyncOpenAI] = None,
        max_retries: int = 3,
        include_stream_usage: Optional[bool] = None,
    ) -> None:
        self._api_key = api_key
        self._api_key_resolver = api_key_resolver
        self._base_url = base_url
        self._client = client
        self._owns_client = client is None
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        self.max_retries = max_retries
        self.include_stream_usage = include_stream_usage

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            resolved_key = self._api_key or (
                self._api_key_resolver() if self._api_key_resolver else None
            )
            if not resolved_key:
                raise ConfigurationError(
                    "OPENAI_API_KEY is required when using provider='openai'"
                )
            kwargs: Dict[str, Any] = {"api_key": resolved_key, "max_retries": 0}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = AsyncOpenAI(**kwargs)
        return self._client

    def _is_official_openai_endpoint(self) -> bool:
        if self._base_url is not None:
            return "api.openai.com" in self._base_url.lower()
        if self._client is not None:
            client_base = str(getattr(self._client, "base_url", "") or "").lower()
            if client_base and "api.openai.com" not in client_base:
                return False
        return True

    def _build_chat_kwargs(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: Optional[int],
        json_mode: bool = False,
        response_schema: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        reasoning = _is_reasoning_model(model)
        kwargs: Dict[str, Any] = {"model": model, "messages": messages}
        if not reasoning:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            if reasoning:
                kwargs["max_completion_tokens"] = max_tokens
            else:
                kwargs["max_tokens"] = max_tokens

        if response_schema is not None:
            raw_title = str(response_schema.get("title") or "structured_output")
            schema_name = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_title)[:64] or "structured_output"
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": response_schema,
                    "strict": False,
                },
            }
        elif json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        if tools:
            kwargs["tools"] = tools

        if stream:
            kwargs["stream"] = True
            should_include_usage = (
                self.include_stream_usage
                if self.include_stream_usage is not None
                else self._is_official_openai_endpoint()
            )
            if should_include_usage:
                kwargs["stream_options"] = {"include_usage": True}

        return kwargs

    async def embed(
        self,
        texts: List[str],
        model: str,
        *,
        dimensions: Optional[int] = None,
    ) -> List[List[float]]:
        client = self._get_client()
        req_kwargs: Dict[str, Any] = {"model": model, "input": texts}
        if dimensions is not None:
            req_kwargs["dimensions"] = dimensions

        for attempt in range(self.max_retries):
            try:
                response = await client.embeddings.create(**req_kwargs)
                by_index = {item.index: item.embedding for item in response.data}
                if len(by_index) != len(texts) or any(i not in by_index for i in range(len(texts))):
                    raise ProviderError(
                        f"OpenAI returned {len(by_index)} embeddings for {len(texts)} inputs"
                    )
                logger.debug(
                    "OpenAI generated %d embedding(s) with model=%s",
                    len(texts),
                    model,
                )
                return [by_index[i] for i in range(len(texts))]
            except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as exc:
                if attempt < self.max_retries - 1:
                    wait_seconds = (2**attempt) + random.uniform(0.0, 0.25)
                    logger.warning(
                        "OpenAI embedding transient error (%s), retrying in %.2fs...",
                        exc,
                        wait_seconds,
                    )
                    await asyncio.sleep(wait_seconds)
                else:
                    raise ProviderError(
                        f"OpenAI embedding failed after retries: {exc}"
                    ) from exc
            except APIError as exc:
                raise ProviderError(f"OpenAI embedding API error: {exc}") from exc
        raise ProviderError("OpenAI embedding failed after retries")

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
        client = self._get_client()
        kwargs = self._build_chat_kwargs(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            response_schema=response_schema,
        )
        for attempt in range(self.max_retries):
            try:
                response = await client.chat.completions.create(**kwargs)
                if not response.choices:
                    raise ProviderError("OpenAI chat response contained no choices")
                content = response.choices[0].message.content or ""
                usage: Dict[str, int] = {}
                if getattr(response, "usage", None) is not None:
                    usage = {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens,
                    }
                return content, usage
            except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as exc:
                if attempt < self.max_retries - 1:
                    wait_seconds = (2**attempt) + random.uniform(0.0, 0.25)
                    logger.warning(
                        "OpenAI chat transient error (model=%s, %s), retrying in %.2fs...",
                        model,
                        exc,
                        wait_seconds,
                    )
                    await asyncio.sleep(wait_seconds)
                else:
                    logger.error(
                        "OpenAI chat failed after retries (model=%s): %s", model, exc
                    )
                    raise ProviderError(
                        f"OpenAI chat failed after retries: {exc}"
                    ) from exc
            except APIError as exc:
                logger.error("OpenAI chat API error (model=%s): %s", model, exc)
                raise ProviderError(f"OpenAI chat API error: {exc}") from exc
        raise ProviderError("OpenAI chat completion failed after retries")

    async def chat_complete_with_tools(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        client = self._get_client()
        kwargs = self._build_chat_kwargs(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
        )
        for attempt in range(self.max_retries):
            try:
                response = await client.chat.completions.create(**kwargs)
                if not response.choices:
                    raise ProviderError("OpenAI tool response contained no choices")
                msg = response.choices[0].message
                raw_calls = getattr(msg, "tool_calls", None) or []
                parsed_calls: List[Dict[str, Any]] = []
                for tc in raw_calls:
                    fn = getattr(tc, "function", None)
                    raw_args = getattr(fn, "arguments", "{}") if fn else "{}"
                    if isinstance(raw_args, dict):
                        args_obj = raw_args
                    else:
                        try:
                            args_obj = json.loads(raw_args) if raw_args else {}
                        except json.JSONDecodeError as exc:
                            raise ProviderError(
                                f"Malformed tool call JSON from model: {exc}"
                            ) from exc
                        if not isinstance(args_obj, dict):
                            raise ProviderError(
                                "Tool call arguments must decode to a JSON object"
                            )
                    parsed_calls.append(
                        {
                            "id": getattr(tc, "id", ""),
                            "name": getattr(fn, "name", "") if fn else "",
                            "arguments": args_obj,
                        }
                    )
                usage: Dict[str, int] = {}
                if getattr(response, "usage", None) is not None:
                    usage = {
                        "prompt_tokens": response.usage.prompt_tokens,
                        "completion_tokens": response.usage.completion_tokens,
                        "total_tokens": response.usage.total_tokens,
                    }
                return {
                    "content": msg.content or "",
                    "tool_calls": parsed_calls,
                    "usage": usage,
                }
            except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as exc:
                if attempt < self.max_retries - 1:
                    await asyncio.sleep((2**attempt) + random.uniform(0.0, 0.25))
                else:
                    raise ProviderError(f"OpenAI tool call failed: {exc}") from exc
            except APIError as exc:
                raise ProviderError(f"OpenAI tool call API error: {exc}") from exc
        raise ProviderError("OpenAI tool completion failed after retries")

    async def describe_images(
        self,
        *,
        model: str,
        prompt: str,
        images: List[Tuple[bytes, str]],
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, Dict[str, int]]:
        parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for raw_bytes, mime_type in images:
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                }
            )
        return await self.chat_complete(
            model=model,
            messages=[{"role": "user", "content": parts}],
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def chat_stream(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> AsyncIterator[Tuple[str, Optional[Dict[str, int]]]]:
        client = self._get_client()
        kwargs = self._build_chat_kwargs(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        stream = None
        for attempt in range(self.max_retries):
            try:
                stream = await client.chat.completions.create(**kwargs)
                break
            except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as exc:
                if attempt < self.max_retries - 1:
                    wait_seconds = (2**attempt) + random.uniform(0.0, 0.25)
                    logger.warning(
                        "OpenAI stream connect error (%s), retrying in %.2fs...",
                        exc,
                        wait_seconds,
                    )
                    await asyncio.sleep(wait_seconds)
                else:
                    raise ProviderError(
                        f"OpenAI streaming failed after retries: {exc}"
                    ) from exc
            except APIError as exc:
                raise ProviderError(f"OpenAI streaming API error: {exc}") from exc

        try:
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
                    delta_obj = getattr(chunk.choices[0], "delta", None)
                    if delta_obj is not None:
                        delta = getattr(delta_obj, "content", None) or ""
                if delta or usage is not None:
                    yield delta, usage
        except APIError as exc:
            raise ProviderError(f"OpenAI streaming API error: {exc}") from exc
        finally:
            if stream is not None:
                close_fn = getattr(stream, "close", None) or getattr(
                    stream, "aclose", None
                )
                if callable(close_fn):
                    res = close_fn()
                    if asyncio.iscoroutine(res):
                        await res

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            close_fn = getattr(self._client, "close", None)
            if close_fn is not None:
                res = close_fn()
                if asyncio.iscoroutine(res):
                    await res
            self._client = None
