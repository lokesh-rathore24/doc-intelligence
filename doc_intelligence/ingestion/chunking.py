"""Text chunking with deterministic recursive splitting and optional LLM chunking."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI

from doc_intelligence.exceptions import ConfigurationError, ValidationError
from doc_intelligence.prompts import CHUNKING_PROMPT

logger = logging.getLogger(__name__)

_MAX_LLM_WINDOW_CHARS = 12000


class Chunker:
    """Split documents into overlapping chunks via recursive or LLM-based strategies."""

    def __init__(
        self,
        *,
        chunk_size: int = 2000,
        chunk_overlap: int = 200,
        min_chunk_size: int = 200,
        strategy: str = "recursive",
        llm_model: str = "gpt-3.5-turbo",
        openai_client: Optional[AsyncOpenAI] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValidationError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValidationError("chunk_overlap must be non-negative")
        if chunk_overlap >= chunk_size:
            raise ValidationError("chunk_overlap must be less than chunk_size")
        if min_chunk_size < 0:
            raise ValidationError("min_chunk_size must be non-negative")
        if strategy not in ("recursive", "llm"):
            raise ValidationError("strategy must be 'recursive' or 'llm'")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.strategy = strategy
        self.llm_model = llm_model
        self._client = openai_client
        self._api_key = api_key
        self._base_url = base_url

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            if not self._api_key:
                raise ConfigurationError(
                    "OPENAI_API_KEY is required when using strategy='llm'"
                )
            kwargs = {"api_key": self._api_key}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = AsyncOpenAI(**kwargs)
        return self._client

    @staticmethod
    def is_markdown(text: str) -> bool:
        """Detect whether text contains common markdown structures."""
        if not text:
            return False
        patterns = (
            r"^#{1,6}\s+.+",
            r"^[\*\-\+]\s+.+",
            r"^\d+\.\s+.+",
        )
        for pattern in patterns:
            if re.search(pattern, text, re.MULTILINE):
                return True
        return "```" in text

    def _split_atomic(self, text: str, max_len: int) -> List[str]:
        """Recursively split text along markdown headers, paragraphs, sentences, then words."""
        stripped = text.strip()
        if not stripped:
            return []
        if len(stripped) <= max_len:
            return [stripped]

        split_patterns = [
            r"(?=\n#{1,4}\s+)",
            r"\n\n+",
            r"\n",
            r"(?<=[.!?])\s+",
            r"\s+",
        ]

        for pattern in split_patterns:
            parts = [p.strip() for p in re.split(pattern, stripped) if p and p.strip()]
            if len(parts) > 1:
                segments: List[str] = []
                for part in parts:
                    if len(part) <= max_len:
                        segments.append(part)
                    else:
                        segments.extend(self._split_atomic(part, max_len))
                return segments

        # Hard character slice when no delimiter can break an oversized token
        return [
            stripped[i : i + max_len] for i in range(0, len(stripped), max_len)
        ]

    def chunk_recursive(
        self, text: str, max_size: Optional[int] = None, overlap: Optional[int] = None
    ) -> List[str]:
        """Deterministic structure- and sentence-aware chunking with overlap."""
        if not text or not text.strip():
            return []

        target_size = max_size or self.chunk_size
        target_overlap = self.chunk_overlap if overlap is None else overlap
        target_overlap = min(target_overlap, max(0, target_size - 1))

        cleaned = text.strip()
        if len(cleaned) <= target_size:
            return [cleaned]

        atoms = self._split_atomic(cleaned, target_size)
        chunks: List[str] = []
        current_parts: List[str] = []
        current_len = 0

        for atom in atoms:
            sep_len = 2 if current_parts else 0
            if current_parts and current_len + sep_len + len(atom) > target_size:
                chunk_text = "\n\n".join(current_parts).strip()
                if chunk_text:
                    chunks.append(chunk_text)

                # Build tail overlap from previous chunk while guaranteeing progress
                if target_overlap > 0:
                    tail = chunk_text[-target_overlap:].strip()
                    # Trim to word boundary so overlap doesn't start mid-word
                    first_space = tail.find(" ")
                    if first_space > 0 and len(tail) > first_space + 1:
                        tail = tail[first_space + 1 :].strip()
                    if tail and len(tail) + 2 + len(atom) <= target_size:
                        current_parts = [tail, atom]
                        current_len = len(tail) + 2 + len(atom)
                    else:
                        current_parts = [atom]
                        current_len = len(atom)
                else:
                    current_parts = [atom]
                    current_len = len(atom)
            else:
                current_parts.append(atom)
                current_len += sep_len + len(atom)

        if current_parts:
            final_chunk = "\n\n".join(current_parts).strip()
            if final_chunk:
                if (
                    chunks
                    and len(final_chunk) < self.min_chunk_size
                    and len(chunks[-1]) + 2 + len(final_chunk) <= int(target_size * 1.25)
                ):
                    chunks[-1] = f"{chunks[-1]}\n\n{final_chunk}"
                else:
                    chunks.append(final_chunk)

        return chunks

    @staticmethod
    def _parse_llm_json(result_text: str) -> List[str]:
        """Parse LLM JSON response into a list of non-empty chunk strings."""
        cleaned = result_text.strip()
        if "```" in cleaned:
            cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
            cleaned = re.sub(r"\n?```\s*$", "", cleaned)

        data = json.loads(cleaned)
        if isinstance(data, list):
            chunks = data
        elif isinstance(data, dict) and "chunks" in data:
            chunks = data["chunks"]
        else:
            raise ValueError("LLM chunking JSON missing 'chunks' list")

        if not isinstance(chunks, list):
            raise ValueError("'chunks' must be a list")

        valid = [c.strip() for c in chunks if isinstance(c, str) and c.strip()]
        if not valid:
            raise ValueError("LLM returned no valid non-empty chunks")
        return valid

    async def _chunk_window_with_llm(self, window_text: str, max_retries: int = 3) -> List[str]:
        """Chunk a single text window with OpenAI LLM, falling back to recursive on failure."""
        client = self._get_client()
        prompt = CHUNKING_PROMPT.format(
            chunk_size=self.chunk_size,
            min_chunk_size=self.min_chunk_size,
            chunk_overlap=self.chunk_overlap,
            text=window_text,
        )
        api_params: Dict[str, Any] = {
            "model": self.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert at intelligently chunking documents while preserving "
                        "semantic meaning and context. Return ONLY valid JSON."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.3,
        }
        if "gpt-4" in self.llm_model or "gpt-3.5" in self.llm_model:
            api_params["response_format"] = {"type": "json_object"}

        for attempt in range(max_retries):
            try:
                response = await client.chat.completions.create(**api_params)
                content = (response.choices[0].message.content or "").strip()
                return self._parse_llm_json(content)
            except Exception as exc:
                logger.warning(
                    "LLM chunking attempt %d/%d failed: %s",
                    attempt + 1,
                    max_retries,
                    exc,
                )

        logger.info("Falling back to recursive chunking for window")
        return self.chunk_recursive(window_text)

    async def chunk_llm(self, text: str) -> List[str]:
        """Split document using LLM semantic chunking, windowing oversized docs."""
        if not text or not text.strip():
            return []

        windows = self.chunk_recursive(
            text,
            max_size=max(_MAX_LLM_WINDOW_CHARS, self.chunk_size * 2),
            overlap=self.chunk_overlap,
        )
        all_chunks: List[str] = []
        for window in windows:
            all_chunks.extend(await self._chunk_window_with_llm(window))
        return all_chunks

    async def chunk_document(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        strategy: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Chunk text and return chunk dicts with metadata."""
        if not text or not text.strip():
            return []

        chosen_strategy = strategy or self.strategy
        if chosen_strategy not in ("recursive", "llm"):
            raise ValidationError("strategy must be 'recursive' or 'llm'")

        is_md = self.is_markdown(text) or bool(
            metadata and metadata.get("file_type") in ("md", "markdown")
        )

        if chosen_strategy == "llm":
            chunks = await self.chunk_llm(text)
        else:
            chunks = self.chunk_recursive(text)

        result: List[Dict[str, Any]] = []
        for idx, chunk_text in enumerate(chunks):
            chunk_meta: Dict[str, Any] = {
                "chunk_index": idx,
                "chunk_size": len(chunk_text),
                "word_count": len(chunk_text.split()),
                "char_count": len(chunk_text),
                "is_markdown": is_md,
                "chunking_method": chosen_strategy,
            }
            if metadata:
                chunk_meta.update(metadata)
            result.append({"text": chunk_text, "metadata": chunk_meta})

        return result
