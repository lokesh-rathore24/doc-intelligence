"""Pluggable passage rerankers for improving retrieval precision."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import httpx

from doc_intelligence.exceptions import ConfigurationError, ProviderError
from doc_intelligence.providers.registry import ProviderRegistry
from doc_intelligence.utils import tokenize

logger = logging.getLogger(__name__)


class BaseReranker(ABC):
    """Abstract interface for reranking candidate retrieved chunks."""

    @abstractmethod
    async def rerank(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        *,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """Reorder and score `chunks` for relevance to `query`, returning up to `top_k`."""


class LexicalOverlapReranker(BaseReranker):
    """Fast zero-API reranker boosting exact phrase and query-term coverage."""

    async def rerank(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        *,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        if top_k <= 0 or not chunks:
            return []
        q_tokens = set(tokenize(query))
        q_lower = query.strip().lower()
        scored: List[tuple[float, Dict[str, Any]]] = []
        for item in chunks:
            text = (item.get("text") or "").lower()
            c_tokens = set(tokenize(text))
            overlap = (len(q_tokens & c_tokens) / len(q_tokens)) if q_tokens else 0.0
            phrase_bonus = 0.25 if (q_lower and len(q_lower) > 3 and q_lower in text) else 0.0
            base = float(item.get("similarity_score") or 0.0)
            combined = min(1.0, 0.55 * base + 0.45 * overlap + phrase_bonus)
            updated = dict(item)
            updated["similarity_score"] = combined
            scored.append((combined, updated))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]


class LLMReranker(BaseReranker):
    """LLM-as-reranker scoring candidate chunks via ProviderRegistry."""

    def __init__(
        self,
        provider_registry: ProviderRegistry,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.providers = provider_registry
        self.provider = provider
        self.model = model

    async def rerank(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        *,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        if top_k <= 0 or not chunks:
            return []
        pname, mname = self.providers.resolve_llm(
            provider=self.provider, model=self.model
        )
        backend = self.providers.get(pname)

        passages = []
        for idx, chunk in enumerate(chunks):
            snippet = (chunk.get("text") or "")[:600].replace("\n", " ")
            passages.append(f"[{idx}] {snippet}")

        prompt = (
            "Score each passage's relevance to the query on a 0.0 to 1.0 scale.\n"
            'Return ONLY valid JSON: {"scores": [{"index": 0, "score": 0.9}, ...]}\n\n'
            f"Query: {query}\n\nPassages:\n" + "\n".join(passages)
        )
        try:
            raw, _ = await backend.chat_complete(
                model=mname,
                messages=[
                    {"role": "system", "content": "You are a passage relevance ranker. Output JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                json_mode=True,
            )
            cleaned = re.sub(r"^```(?:json)?\s*\n?|\n?```\s*$", "", raw.strip())
            parsed = json.loads(cleaned)
            score_map: Dict[int, float] = {}
            for entry in parsed.get("scores") or []:
                if isinstance(entry, dict) and "index" in entry and "score" in entry:
                    val = float(entry["score"])
                    if math.isfinite(val):
                        score_map[int(entry["index"])] = max(0.0, min(1.0, val))
        except Exception as exc:
            logger.warning("LLMReranker fallback to input order: %s", exc)
            return chunks[:top_k]

        scored_pairs: List[tuple[float, float, Dict[str, Any]]] = []
        for idx, chunk in enumerate(chunks):
            item = dict(chunk)
            orig = float(chunk.get("similarity_score") or 0.0)
            new_score = score_map[idx] if idx in score_map else 0.0
            item["similarity_score"] = new_score
            scored_pairs.append((new_score, orig, item))
        scored_pairs.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [item for _, _, item in scored_pairs[:top_k]]


class CohereReranker(BaseReranker):
    """Cohere Rerank API adapter using httpx (no extra package required)."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: str = "rerank-v3.5",
        base_url: str = "https://api.cohere.com/v2/rerank",
        http_client: Optional[httpx.AsyncClient] = None,
        max_retries: int = 3,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        self._api_key = api_key
        self.model = model
        self.base_url = base_url
        self._http_client = http_client
        self._owns_client = http_client is None
        self.max_retries = max_retries

    async def rerank(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        *,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        import os

        if top_k <= 0 or not chunks:
            return []
        key = self._api_key or os.getenv("COHERE_API_KEY")
        if not key:
            raise ConfigurationError("COHERE_API_KEY is required for CohereReranker")

        if self._http_client is None and self._owns_client:
            self._http_client = httpx.AsyncClient(timeout=30.0)
        client = self._http_client
        if client is None:
            raise ConfigurationError("CohereReranker HTTP client unavailable")

        payload = {
            "model": self.model,
            "query": query,
            "documents": [c.get("text", "") for c in chunks],
            "top_n": min(top_k, len(chunks)),
        }
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        data: Optional[Dict[str, Any]] = None
        for attempt in range(self.max_retries):
            try:
                resp = await client.post(self.base_url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                if attempt < self.max_retries - 1:
                    await asyncio.sleep((2**attempt) + random.uniform(0.0, 0.25))
                    continue
                raise ProviderError(f"Cohere rerank HTTP error: {exc}") from exc

            if resp.status_code in (408, 429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                await asyncio.sleep((2**attempt) + random.uniform(0.0, 0.25))
                continue
            if resp.status_code >= 400:
                raise ProviderError(
                    f"Cohere rerank error ({resp.status_code}): {resp.text}"
                )
            try:
                data = resp.json()
            except ValueError as exc:
                raise ProviderError(f"Invalid Cohere rerank JSON response: {exc}") from exc
            break

        if not isinstance(data, dict):
            raise ProviderError("Cohere rerank failed after retries")

        reranked: List[Dict[str, Any]] = []
        for entry in data.get("results") or []:
            idx = int(entry["index"])
            if 0 <= idx < len(chunks):
                score = float(entry["relevance_score"])
                if not math.isfinite(score):
                    score = 0.0
                item = dict(chunks[idx])
                item["similarity_score"] = max(0.0, min(1.0, score))
                reranked.append(item)
        return reranked[:top_k]

    async def close(self) -> None:
        if self._owns_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
