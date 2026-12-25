"""Google Gemini provider via the Gemini REST API (using httpx)."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

import httpx

from doc_intelligence.exceptions import ConfigurationError, ProviderError
from doc_intelligence.providers.base import BaseModelProvider

logger = logging.getLogger(__name__)

_DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_GEMINI_MAX_EMBED_BATCH = 100
_BLOCKED_FINISH_REASONS = {
    "SAFETY",
    "RECITATION",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
}


def _clean_model_name(model: str) -> str:
    return model[len("models/") :] if model.startswith("models/") else model


def _extract_gemini_error(resp: httpx.Response) -> str:
    try:
        payload = resp.json()
        if isinstance(payload, dict) and "error" in payload:
            err = payload["error"]
            if isinstance(err, dict):
                return err.get("message") or json.dumps(err)
            return str(err)
    except Exception:
        pass
    return resp.text or f"HTTP {resp.status_code}"


def _convert_openai_tools_to_gemini(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    declarations = []
    for tool in tools:
        fn = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        decl: Dict[str, Any] = {
            "name": fn["name"],
            "description": fn.get("description", ""),
        }
        if "parameters" in fn:
            decl["parameters"] = fn["parameters"]
        declarations.append(decl)
    return [{"functionDeclarations": declarations}] if declarations else []


def _build_gemini_payload(
    *,
    messages: List[Dict[str, Any]],
    temperature: float,
    max_tokens: Optional[int],
    json_mode: bool = False,
    response_schema: Optional[Dict[str, Any]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    system_parts: List[str] = []
    contents: List[Dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            if isinstance(content, str) and content:
                system_parts.append(content)
            continue

        if role == "tool":
            tool_name = msg.get("name") or "tool"
            try:
                parsed_resp = (
                    json.loads(content) if isinstance(content, str) else content
                )
                if not isinstance(parsed_resp, dict):
                    parsed_resp = {"result": parsed_resp}
            except Exception:
                parsed_resp = {"result": str(content)}
            part = {
                "functionResponse": {
                    "name": tool_name,
                    "response": parsed_resp,
                }
            }
            if contents and contents[-1]["role"] == "user":
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})
            continue

        gemini_role = "model" if role == "assistant" else "user"
        msg_parts: List[Dict[str, Any]] = []
        if isinstance(content, str) and content:
            msg_parts.append({"text": content})
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    msg_parts.append({"text": item.get("text", "")})
                elif isinstance(item, dict) and item.get("type") == "inline_data":
                    msg_parts.append({"inlineData": item["inline_data"]})

        if role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                msg_parts.append(
                    {
                        "functionCall": {
                            "name": tc["name"],
                            "args": tc.get("arguments") or {},
                        }
                    }
                )

        if not msg_parts:
            continue

        if contents and contents[-1]["role"] == gemini_role:
            contents[-1]["parts"].extend(msg_parts)
        else:
            contents.append({"role": gemini_role, "parts": msg_parts})

    if not contents:
        contents.append({"role": "user", "parts": [{"text": ""}]})

    generation_config: Dict[str, Any] = {"temperature": temperature}
    if max_tokens is not None:
        generation_config["maxOutputTokens"] = max_tokens
    if response_schema is not None:
        generation_config["responseMimeType"] = "application/json"
        generation_config["responseSchema"] = response_schema
    elif json_mode:
        generation_config["responseMimeType"] = "application/json"

    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": generation_config,
    }
    if system_parts:
        payload["systemInstruction"] = {
            "parts": [{"text": "\n\n".join(system_parts)}]
        }
    if tools:
        gemini_tools = _convert_openai_tools_to_gemini(tools)
        if gemini_tools:
            payload["tools"] = gemini_tools
    return payload


def _parse_gemini_response(
    data: Dict[str, Any]
) -> Tuple[str, List[Dict[str, Any]], Optional[Dict[str, int]]]:
    prompt_feedback = data.get("promptFeedback") or {}
    if prompt_feedback.get("blockReason"):
        raise ProviderError(
            f"Gemini blocked prompt: {prompt_feedback['blockReason']}"
        )

    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    candidates = data.get("candidates") or []
    if candidates:
        cand = candidates[0]
        finish_reason = cand.get("finishReason")
        parts = (cand.get("content") or {}).get("parts") or []
        for part in parts:
            if not isinstance(part, dict):
                continue
            if "text" in part:
                text_parts.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "name": fc.get("name", ""),
                        "arguments": fc.get("args") or {},
                    }
                )
        if (
            not text_parts
            and not tool_calls
            and finish_reason in _BLOCKED_FINISH_REASONS
        ):
            raise ProviderError(
                f"Gemini response stopped due to {finish_reason}"
            )

    usage: Optional[Dict[str, int]] = None
    usage_meta = data.get("usageMetadata")
    if isinstance(usage_meta, dict):
        prompt_t = int(usage_meta.get("promptTokenCount") or 0)
        cand_t = int(usage_meta.get("candidatesTokenCount") or 0)
        total_t = int(usage_meta.get("totalTokenCount") or (prompt_t + cand_t))
        usage = {
            "prompt_tokens": prompt_t,
            "completion_tokens": cand_t,
            "total_tokens": total_t,
        }
    return "".join(text_parts), tool_calls, usage


class GeminiProvider(BaseModelProvider):
    """Google Gemini API provider for chat completions, streaming, embeddings, tools, and vision."""

    provider_name = "gemini"
    supports_vision = True
    supports_tools = True
    max_embed_batch_size = _GEMINI_MAX_EMBED_BATCH
    default_llm_model = "gemini-2.5-flash"
    default_embedding_model = "gemini-embedding-001"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        api_key_resolver: Optional[Callable[[], Optional[str]]] = None,
        base_url: str = _DEFAULT_GEMINI_BASE_URL,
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
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is required when using provider='gemini'"
            )
        return resolved

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=120.0)
        return self._http_client

    async def _post_with_retry(
        self, url: str, payload: Dict[str, Any], headers: Dict[str, str]
    ) -> Dict[str, Any]:
        client = self._get_client()
        for attempt in range(self.max_retries):
            try:
                resp = await client.post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                if attempt < self.max_retries - 1:
                    wait_seconds = 2**attempt
                    logger.warning(
                        "Gemini HTTP error (%s), retrying in %ds...", exc, wait_seconds
                    )
                    await asyncio.sleep(wait_seconds)
                    continue
                logger.error(
                    "Gemini HTTP error after %d attempts: %s", self.max_retries, exc
                )
                raise ProviderError(f"Gemini HTTP error: {exc}") from exc

            if resp.status_code in (429, 503) and attempt < self.max_retries - 1:
                wait_seconds = 2**attempt
                logger.warning(
                    "Gemini HTTP %d, retrying in %ds...", resp.status_code, wait_seconds
                )
                await asyncio.sleep(wait_seconds)
                continue
            if resp.status_code >= 400:
                err_msg = _extract_gemini_error(resp)
                logger.error("Gemini API error (%d): %s", resp.status_code, err_msg)
                raise ProviderError(
                    f"Gemini API error ({resp.status_code}): {err_msg}"
                )
            return resp.json()
        raise ProviderError("Gemini request failed after retries")

    async def embed(
        self,
        texts: List[str],
        model: str,
        *,
        dimensions: Optional[int] = None,
    ) -> List[List[float]]:
        api_key = self._resolve_key()
        clean_model = _clean_model_name(model)
        url = f"{self._base_url}/models/{clean_model}:batchEmbedContents"

        all_vectors: List[List[float]] = []
        for start in range(0, len(texts), _GEMINI_MAX_EMBED_BATCH):
            batch = texts[start : start + _GEMINI_MAX_EMBED_BATCH]
            requests_payload = []
            for text in batch:
                req_item: Dict[str, Any] = {
                    "model": f"models/{clean_model}",
                    "content": {"parts": [{"text": text}]},
                }
                if dimensions is not None:
                    req_item["outputDimensionality"] = dimensions
                requests_payload.append(req_item)

            data = await self._post_with_retry(
                url,
                {"requests": requests_payload},
                headers={"x-goog-api-key": api_key},
            )
            embeddings = data.get("embeddings") or []
            if len(embeddings) != len(batch):
                raise ProviderError(
                    f"Gemini returned {len(embeddings)} embeddings for {len(batch)} inputs"
                )
            all_vectors.extend(item["values"] for item in embeddings)

        logger.debug(
            "Gemini generated %d embedding(s) with model=%s",
            len(all_vectors),
            clean_model,
        )
        return all_vectors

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
        clean_model = _clean_model_name(model)
        url = f"{self._base_url}/models/{clean_model}:generateContent"
        payload = _build_gemini_payload(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            response_schema=response_schema,
        )
        data = await self._post_with_retry(
            url, payload, headers={"x-goog-api-key": api_key}
        )
        text, _calls, usage = _parse_gemini_response(data)
        return text, usage or {}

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
        clean_model = _clean_model_name(model)
        url = f"{self._base_url}/models/{clean_model}:generateContent"
        payload = _build_gemini_payload(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
        )
        data = await self._post_with_retry(
            url, payload, headers={"x-goog-api-key": api_key}
        )
        text, calls, usage = _parse_gemini_response(data)
        return {"content": text, "tool_calls": calls, "usage": usage or {}}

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
            parts.append(
                {
                    "type": "inline_data",
                    "inline_data": {
                        "mimeType": mime_type,
                        "data": base64.b64encode(raw_bytes).decode("ascii"),
                    },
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
        api_key = self._resolve_key()
        clean_model = _clean_model_name(model)
        url = f"{self._base_url}/models/{clean_model}:streamGenerateContent?alt=sse"
        payload = _build_gemini_payload(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
        )
        client = self._get_client()

        for attempt in range(self.max_retries):
            try:
                async with client.stream(
                    "POST",
                    url,
                    json=payload,
                    headers={"x-goog-api-key": api_key},
                ) as resp:
                    if resp.status_code in (429, 503) and attempt < self.max_retries - 1:
                        await resp.aread()
                        await asyncio.sleep(2**attempt)
                        continue
                    if resp.status_code >= 400:
                        await resp.aread()
                        raise ProviderError(
                            f"Gemini streaming error ({resp.status_code}): {_extract_gemini_error(resp)}"
                        )
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        raw = line[6:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            chunk_data = json.loads(raw)
                        except json.JSONDecodeError as exc:
                            raise ProviderError(
                                f"Malformed JSON chunk in Gemini stream: {exc}"
                            ) from exc
                        delta, _calls, usage = _parse_gemini_response(chunk_data)
                        if delta or usage is not None:
                            yield delta, usage
                    return
            except httpx.HTTPError as exc:
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2**attempt)
                    continue
                logger.error(
                    "Gemini streaming HTTP error (model=%s): %s", clean_model, exc
                )
                raise ProviderError(f"Gemini streaming HTTP error: {exc}") from exc

    async def close(self) -> None:
        if self._owns_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
