"""Pluggable passage rerankers for improving retrieval precision."""

from __future__ import annotations

import json
import logging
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
        if not chunks:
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
        if not chunks:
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
            score_map = {
                int(entry["index"]): max(0.0, min(1.0, float(entry["score"])))
                for entry in (parsed.get("scores") or [])
                if "index" in entry and "score" in entry
            }
        except Exception as exc:
            logger.warning("LLMReranker fallback to input order: %s", exc)
            return chunks[:top_k]

        rescored: List[Dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            item = dict(chunk)
            if idx in score_map:
                item["similarity_score"] = score_map[idx]
            rescored.append(item)
        rescored.sort(
            key=lambda c: float(c.get("similarity_score") or 0.0), reverse=True
        )
        return rescored[:top_k]


class CohereReranker(BaseReranker):
    """Cohere Rerank API adapter using httpx (no extra package required)."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: str = "rerank-v3.5",
        base_url: str = "https://api.cohere.com/v2/rerank",
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.base_url = base_url
        self._http_client = http_client

    async def rerank(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        *,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        import os

        if not chunks:
            return []
        key = self._api_key or os.getenv("COHERE_API_KEY")
        if not key:
            raise ConfigurationError("COHERE_API_KEY is required for CohereReranker")

        client = self._http_client or httpx.AsyncClient(timeout=30.0)
        owns_client = self._http_client is None
        try:
            resp = await client.post(
                self.base_url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": self.model,
                    "query": query,
                    "documents": [c.get("text", "") for c in chunks],
                    "top_n": min(top_k, len(chunks)),
                },
            )
            if resp.status_code >= 400:
                raise ProviderError(
                    f"Cohere rerank error ({resp.status_code}): {resp.text}"
                )
            data = resp.json()
        finally:
            if owns_client:
                await client.aclose()

        reranked: List[Dict[str, Any]] = []
        for entry in data.get("results") or []:
            idx = int(entry["index"])
            if 0 <= idx < len(chunks):
                item = dict(chunks[idx])
                item["similarity_score"] = float(entry["relevance_score"])
                reranked.append(item)
        return reranked[:top_k]
