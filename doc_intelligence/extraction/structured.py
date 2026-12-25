"""Schema-driven structured extraction and document enrichment via LLMs."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel

from doc_intelligence.exceptions import ExtractionError, ProviderError
from doc_intelligence.providers.base import BaseModelProvider

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    m = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", cleaned)
    if m:
        return m.group(1).strip()
    return cleaned


def _merge_extracted_dicts(base: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    """Merge multi-window extracted JSON dicts preserving populated scalars and extending lists."""
    merged = dict(base)
    for k, v in incoming.items():
        if v is None:
            continue
        existing = merged.get(k)
        if existing is None:
            merged[k] = list(v) if isinstance(v, list) else v
        elif isinstance(existing, list) and isinstance(v, list):
            new_list = list(existing)
            for item in v:
                if item not in new_list:
                    new_list.append(item)
            merged[k] = new_list
        elif isinstance(existing, dict) and isinstance(v, dict):
            merged[k] = _merge_extracted_dicts(existing, v)
        elif isinstance(existing, str) and not existing.strip() and isinstance(v, str):
            merged[k] = v
    return merged


class StructuredExtractor:
    """Extracts typed Pydantic schemas and document summaries from text."""

    def __init__(self, *, window_chars: int = 16000, window_overlap: int = 400) -> None:
        if window_chars < 1:
            raise ValueError("window_chars must be >= 1")
        if window_overlap < 0 or window_overlap >= window_chars:
            raise ValueError("window_overlap must be >= 0 and < window_chars")
        self.window_chars = window_chars
        self.window_overlap = window_overlap

    async def extract_raw_schema(
        self,
        *,
        text: str,
        json_schema: Dict[str, Any],
        provider: BaseModelProvider,
        model: str,
        instructions: Optional[str] = None,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        """Extract merged raw dict matching a JSON schema from document text."""
        if not text or not text.strip():
            raise ExtractionError("Cannot extract structured data from empty text")

        step = max(1, self.window_chars - self.window_overlap)
        windows: List[str] = []
        pos = 0
        while pos < len(text):
            windows.append(text[pos : pos + self.window_chars])
            if pos + self.window_chars >= len(text):
                break
            pos += step

        merged_data: Dict[str, Any] = {}
        extra_note = (
            f"\nAdditional instructions: {instructions.strip()}"
            if instructions
            else ""
        )

        for idx, window in enumerate(windows):
            prompt = (
                "Extract structured data matching the target JSON schema from the document excerpt below.\n"
                "Return ONLY valid JSON matching the schema. Use null or [] for missing fields; never fabricate values."
                f"{extra_note}\n\n"
                f"Target JSON Schema:\n{json.dumps(json_schema, indent=2)}\n\n"
                f"Document Excerpt ({idx + 1}/{len(windows)}):\n{window}"
            )
            raw_reply, _usage = await provider.chat_complete(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise document information extraction engine. Output valid JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                json_mode=True,
                response_schema=json_schema,
            )
            try:
                parsed = json.loads(_strip_json_fences(raw_reply))
            except json.JSONDecodeError as exc:
                raise ProviderError(
                    f"Model returned invalid JSON during structured extraction: {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise ProviderError(
                    f"Structured extraction expected JSON object, got {type(parsed).__name__}"
                )
            merged_data = (
                parsed
                if not merged_data
                else _merge_extracted_dicts(merged_data, parsed)
            )

        return merged_data

    async def extract(
        self,
        *,
        text: str,
        schema: Type[T],
        provider: BaseModelProvider,
        model: str,
        instructions: Optional[str] = None,
        temperature: float = 0.1,
    ) -> T:
        """Extract a validated Pydantic model instance from document text."""
        merged_data = await self.extract_raw_schema(
            text=text,
            json_schema=schema.model_json_schema(),
            provider=provider,
            model=model,
            instructions=instructions,
            temperature=temperature,
        )
        try:
            return schema.model_validate(merged_data)
        except Exception as exc:
            raise ExtractionError(
                f"Extracted JSON failed validation for {schema.__name__}: {exc}"
            ) from exc

    async def summarize_and_enrich(
        self,
        *,
        text: str,
        filename: str,
        provider: BaseModelProvider,
        model: str,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Generate a concise summary, document_type, language, and key_topics dict."""
        if not text or not text.strip():
            raise ExtractionError(
                f"Cannot summarize empty document content for '{filename}'"
            )
        excerpt = text[: self.window_chars]
        prompt = (
            f"Analyze the document '{filename}' and return ONLY valid JSON with keys:\n"
            '- "summary": concise 2-4 sentence executive summary\n'
            '- "document_type": short category (e.g. policy, contract, runbook, invoice, report, api_docs, notes)\n'
            '- "language": ISO 639-1 language code (e.g. "en")\n'
            '- "key_topics": list of up to 8 concise topic tags\n\n'
            f"Document:\n{excerpt}"
        )
        raw_reply, _usage = await provider.chat_complete(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You analyze documents and return strict JSON metadata.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            json_mode=True,
        )
        try:
            data = json.loads(_strip_json_fences(raw_reply))
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object")
        except Exception as exc:
            raise ExtractionError(
                f"Failed to parse document enrichment JSON for '{filename}': {exc}"
            ) from exc

        raw_topics = data.get("key_topics") or []
        if isinstance(raw_topics, str):
            topics = [t.strip() for t in re.split(r"[,;\n]+", raw_topics) if t.strip()]
        elif isinstance(raw_topics, list):
            topics = [str(t).strip() for t in raw_topics if str(t).strip()]
        else:
            topics = []

        return {
            "summary": str(data.get("summary") or "").strip(),
            "document_type": str(data.get("document_type") or "unknown").strip(),
            "language": str(data.get("language") or "en").strip(),
            "key_topics": topics,
        }
