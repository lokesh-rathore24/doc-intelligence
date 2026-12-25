"""Anthropic Claude model provider via the Anthropic Messages REST API (using httpx)."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

import httpx

from doc_intelligence.exceptions import ConfigurationError, ProviderError
from doc_intelligence.providers.base import BaseModelProvider

logger = logging.getLogger(__name__)

_DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
_DEFAULT_ANTHROPIC_VERSION = "2023-06-01"


def _build_anthropic_payload(
    *,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float,
    max_tokens: Optional[int],
    tools: Optional[List[Dict[str, Any]]] = None,
    stream: bool = False,
) -> Dict[str, Any]:
    system_parts: List[str] = []
    anthropic_msgs: List[Dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            if isinstance(content, str) and content:
                system_parts.append(content)
            continue

        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": content if isinstance(content, str) else json.dumps(content),
            }
            if anthropic_msgs and anthropic_msgs[-1]["role"] == "user":
                if isinstance(anthropic_msgs[-1]["content"], str):
                    anthropic_msgs[-1]["content"] = [
                        {"type": "text", "text": anthropic_msgs[-1]["content"]}
                    ]
                anthropic_msgs[-1]["content"].append(block)
            else:
                anthropic_msgs.append({"role": "user", "content": [block]})
            continue

        mapped_role = "assistant" if role == "assistant" else "user"
        if role == "assistant" and msg.get("tool_calls"):
            blocks: List[Dict[str, Any]] = []
            if isinstance(content, str) and content:
                blocks.append({"type": "text", "text": content})
            for tc in msg["tool_calls"]:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": tc.get("arguments") or {},
                    }
                )
            anthropic_msgs.append({"role": "assistant", "content": blocks})
        elif isinstance(content, list):
            anthropic_msgs.append({"role": mapped_role, "content": content})
        else:
            anthropic_msgs.append({"role": mapped_role, "content": str(content)})

    if not anthropic_msgs:
        anthropic_msgs.append({"role": "user", "content": ""})

    payload: Dict[str, Any] = {
        "model": model,
        "messages": anthropic_msgs,
        "max_tokens": max_tokens or 4096,
        "temperature": temperature,
    }
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)
    if tools:
        payload["tools"] = [
            {
                "name": (t.get("function") or t)["name"],
                "description": (t.get("function") or t).get("description", ""),
                "input_schema": (t.get("function") or t).get(
                    "parameters", {"type": "object", "properties": {}}
                ),
            }
            for t in tools
        ]
    if stream:
        payload["stream"] = True
    return payload


class AnthropicProvider(BaseModelProvider):
    """Anthropic Claude provider for chat, streaming, tool calling, and vision."""

    provider_name = "anthropic"
    supports_vision = True
    supports_tools = True
    default_llm_model = "claude-3-5-sonnet-latest"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        api_key_resolver: Optional[Callable[[], Optional[str]]] = None,
        base_url: str = _DEFAULT_ANTHROPIC_BASE_URL,
        http_client: Optional[httpx.AsyncClient] = None,
        max_retries: int = 3,
    ) -> None:
        self._api_key = api_key
        self._api_key_resolver = api_key_resolver
        self._base_url = base_url.rstrip("/")
        self._http_client = http_client
        self._owns_client = http_client is None
        self.max_retries = max_retries

    def _resolve_key(self) -> str:
        resolved = self._api_key or (
            self._api_key_resolver() if self._api_key_resolver else None
        )
        if not resolved:
            raise ConfigurationError(
                "ANTHROPIC_API_KEY is required when using provider='anthropic'"
            )
        return resolved

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=120.0)
        return self._http_client

    def _headers(self, api_key: str) -> Dict[str, str]:
        return {
            "x-api-key": api_key,
            "anthropic-version": _DEFAULT_ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

    async def embed(
        self,
        texts: List[str],
        model: str,
        *,
        dimensions: Optional[int] = None,
    ) -> List[List[float]]:
        raise ProviderError(
            "Anthropic does not provide a native embeddings API. "
            "Configure embedding_provider='openai' or 'gemini' on the Knowledge Base."
        )

    async def _post_with_retry(
        self, url: str, payload: Dict[str, Any], headers: Dict[str, str]
    ) -> Dict[str, Any]:
        client = self._get_client()
        for attempt in range(self.max_retries):
            try:
                resp = await client.post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2**attempt)
                    continue
                raise ProviderError(f"Anthropic HTTP error: {exc}") from exc

            if resp.status_code in (429, 529, 503) and attempt < self.max_retries - 1:
                await asyncio.sleep(2**attempt)
                continue
            if resp.status_code >= 400:
                raise ProviderError(
                    f"Anthropic API error ({resp.status_code}): {resp.text}"
                )
            return resp.json()
        raise ProviderError("Anthropic request failed after retries")

    @staticmethod
    def _parse_response(
        data: Dict[str, Any]
    ) -> Tuple[str, List[Dict[str, Any]], Dict[str, int]]:
        texts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        for block in data.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                texts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    {
                        "id": block.get("id", ""),
                        "name": block.get("name", ""),
                        "arguments": block.get("input") or {},
                    }
                )
        raw_usage = data.get("usage") or {}
        usage: Dict[str, int] = {}
        if raw_usage:
            in_t = int(raw_usage.get("input_tokens") or 0)
            out_t = int(raw_usage.get("output_tokens") or 0)
            usage = {
                "prompt_tokens": in_t,
                "completion_tokens": out_t,
                "total_tokens": in_t + out_t,
            }
        return "".join(texts), tool_calls, usage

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
        api_key = self._resolve_key()
        eff_messages = list(messages)
        if json_mode or response_schema is not None:
            schema_note = (
                f" Return ONLY valid JSON matching schema: {json.dumps(response_schema)}"
                if response_schema is not None
                else " Return ONLY valid JSON."
            )
            eff_messages.append({"role": "system", "content": schema_note.strip()})
        payload = _build_anthropic_payload(
            model=model,
            messages=eff_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        data = await self._post_with_retry(
            f"{self._base_url}/messages", payload, self._headers(api_key)
        )
        text, _calls, usage = self._parse_response(data)
        return text, usage

    async def chat_complete_with_tools(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        api_key = self._resolve_key()
        payload = _build_anthropic_payload(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
        )
        data = await self._post_with_retry(
            f"{self._base_url}/messages", payload, self._headers(api_key)
        )
        text, calls, usage = self._parse_response(data)
        return {"content": text, "tool_calls": calls, "usage": usage}

    async def describe_images(
        self,
        *,
        model: str,
        prompt: str,
        images: List[Tuple[bytes, str]],
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, Dict[str, int]]:
        blocks: List[Dict[str, Any]] = []
        for raw_bytes, mime_type in images:
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime_type,
                        "data": base64.b64encode(raw_bytes).decode("ascii"),
                    },
                }
            )
        blocks.append({"type": "text", "text": prompt})
        return await self.chat_complete(
            model=model,
            messages=[{"role": "user", "content": blocks}],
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
        api_key = self._resolve_key()
        payload = _build_anthropic_payload(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        client = self._get_client()
        in_tokens = 0
        out_tokens = 0

        for attempt in range(self.max_retries):
            try:
                async with client.stream(
                    "POST",
                    f"{self._base_url}/messages",
                    json=payload,
                    headers=self._headers(api_key),
                ) as resp:
                    if resp.status_code in (429, 529, 503) and attempt < self.max_retries - 1:
                        await resp.aread()
                        await asyncio.sleep(2**attempt)
                        continue
                    if resp.status_code >= 400:
                        await resp.aread()
                        raise ProviderError(
                            f"Anthropic streaming error ({resp.status_code}): {resp.text}"
                        )
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        raw = line[6:].strip()
                        if not raw:
                            continue
                        try:
                            event = json.loads(raw)
                        except json.JSONDecodeError as exc:
                            raise ProviderError(
                                f"Malformed JSON in Anthropic stream: {exc}"
                            ) from exc
                        etype = event.get("type")
                        if etype == "message_start":
                            in_tokens = int(
                                ((event.get("message") or {}).get("usage") or {}).get(
                                    "input_tokens"
                                )
                                or 0
                            )
                        elif etype == "content_block_delta":
                            delta_text = (event.get("delta") or {}).get("text") or ""
                            if delta_text:
                                yield delta_text, None
                        elif etype == "message_delta":
                            out_tokens = int(
                                (event.get("usage") or {}).get("output_tokens")
                                or out_tokens
                            )
                            yield "", {
                                "prompt_tokens": in_tokens,
                                "completion_tokens": out_tokens,
                                "total_tokens": in_tokens + out_tokens,
                            }
                    return
            except httpx.HTTPError as exc:
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2**attempt)
                    continue
                raise ProviderError(f"Anthropic streaming HTTP error: {exc}") from exc

    async def close(self) -> None:
        if self._owns_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
