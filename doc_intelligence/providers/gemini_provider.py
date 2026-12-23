"""Google Gemini provider via the Gemini REST API (using httpx)."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

import httpx

from doc_intelligence.exceptions import ConfigurationError, ProviderError
from doc_intelligence.providers.base import BaseModelProvider

logger = logging.getLogger(__name__)

_DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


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


def _build_gemini_payload(
    *,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: Optional[int],
    json_mode: bool = False,
) -> Dict[str, Any]:
    system_parts: List[str] = []
    contents: List[Dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if not content:
            continue
        if role == "system":
            system_parts.append(content)
            continue

        gemini_role = "model" if role == "assistant" else "user"
        if contents and contents[-1]["role"] == gemini_role:
            contents[-1]["parts"].append({"text": content})
        else:
            contents.append({"role": gemini_role, "parts": [{"text": content}]})

    if not contents:
        contents.append({"role": "user", "parts": [{"text": ""}]})

    generation_config: Dict[str, Any] = {"temperature": temperature}
    if max_tokens is not None:
        generation_config["maxOutputTokens"] = max_tokens
    if json_mode:
        generation_config["responseMimeType"] = "application/json"

    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": generation_config,
    }
    if system_parts:
        payload["systemInstruction"] = {
            "parts": [{"text": "\n\n".join(system_parts)}]
        }
    return payload


def _parse_gemini_text_and_usage(
    data: Dict[str, Any]
) -> Tuple[str, Optional[Dict[str, int]]]:
    text_parts: List[str] = []
    candidates = data.get("candidates") or []
    if candidates:
        parts = (candidates[0].get("content") or {}).get("parts") or []
        for part in parts:
            if isinstance(part, dict) and "text" in part:
                text_parts.append(part["text"])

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
    return "".join(text_parts), usage


class GeminiProvider(BaseModelProvider):
    """Google Gemini API provider for chat completions, streaming, and embeddings."""

    provider_name = "gemini"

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
                logger.error("Gemini HTTP error after %d attempts: %s", self.max_retries, exc)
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

    async def embed(self, texts: List[str], model: str) -> List[List[float]]:
        api_key = self._resolve_key()
        clean_model = _clean_model_name(model)
        url = f"{self._base_url}/models/{clean_model}:batchEmbedContents"
        payload = {
            "requests": [
                {
                    "model": f"models/{clean_model}",
                    "content": {"parts": [{"text": text}]},
                }
                for text in texts
            ]
        }
        data = await self._post_with_retry(
            url, payload, headers={"x-goog-api-key": api_key}
        )
        embeddings = data.get("embeddings") or []
        if len(embeddings) != len(texts):
            raise ProviderError(
                f"Gemini returned {len(embeddings)} embeddings for {len(texts)} inputs"
            )
        logger.debug(
            "Gemini generated %d embedding(s) with model=%s",
            len(embeddings),
            clean_model,
        )
        return [item["values"] for item in embeddings]

    async def chat_complete(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> Tuple[str, Dict[str, int]]:
        api_key = self._resolve_key()
        clean_model = _clean_model_name(model)
        url = f"{self._base_url}/models/{clean_model}:generateContent"
        payload = _build_gemini_payload(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        data = await self._post_with_retry(
            url, payload, headers={"x-goog-api-key": api_key}
        )
        text, usage = _parse_gemini_text_and_usage(data)
        return text, usage or {}

    async def chat_stream(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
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
        try:
            async with client.stream(
                "POST",
                url,
                json=payload,
                headers={"x-goog-api-key": api_key},
            ) as resp:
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
                    chunk_data = json.loads(raw)
                    delta, usage = _parse_gemini_text_and_usage(chunk_data)
                    if delta or usage is not None:
                        yield delta, usage
        except httpx.HTTPError as exc:
            logger.error("Gemini streaming HTTP error (model=%s): %s", clean_model, exc)
            raise ProviderError(f"Gemini streaming HTTP error: {exc}") from exc

    async def close(self) -> None:
        if self._owns_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
