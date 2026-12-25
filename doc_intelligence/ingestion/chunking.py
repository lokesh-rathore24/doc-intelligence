"""Text chunking with structure-, block-, and token-aware splitting plus optional LLM chunking."""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from openai import AsyncOpenAI

from doc_intelligence.exceptions import ValidationError
from doc_intelligence.prompts import CHUNKING_PROMPT
from doc_intelligence.providers.base import BaseModelProvider
from doc_intelligence.providers.gemini_provider import GeminiProvider
from doc_intelligence.providers.openai_provider import OpenAIProvider
from doc_intelligence.providers.registry import ProviderRegistry

if TYPE_CHECKING:
    from doc_intelligence.ingestion.extractors import ExtractedBlock

logger = logging.getLogger(__name__)

_MAX_LLM_WINDOW_CHARS = 12000
_FENCED_CODE_RE = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~)", re.MULTILINE)


def _load_tiktoken_encoder():
    try:
        import tiktoken  # type: ignore

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


_TIKTOKEN_ENC = _load_tiktoken_encoder()


def count_units(text: str, unit: str = "chars") -> int:
    """Measure text length in characters or approximate/exact tokens."""
    if unit == "tokens":
        if not text:
            return 0
        if _TIKTOKEN_ENC is not None:
            return len(_TIKTOKEN_ENC.encode(text))
        # Fast heuristic (~4 chars/token) when tiktoken is not installed
        return max(1, (len(text) + 3) // 4)
    return len(text)


class Chunker:
    """Split documents into overlapping chunks via recursive or LLM-based strategies."""

    def __init__(
        self,
        *,
        chunk_size: int = 2000,
        chunk_overlap: int = 200,
        min_chunk_size: int = 200,
        strategy: str = "recursive",
        size_unit: str = "chars",
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        provider_registry: Optional[ProviderRegistry] = None,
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
        if size_unit not in ("chars", "tokens"):
            raise ValidationError("size_unit must be 'chars' or 'tokens'")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.strategy = strategy
        self.size_unit = size_unit
        self.llm_provider = llm_provider or "openai"
        self.llm_model = llm_model or "gpt-4o-mini"
        self._provider_registry = provider_registry
        self._client = openai_client
        self._api_key = api_key
        self._base_url = base_url

    def _measure(self, text: str) -> int:
        return count_units(text, self.size_unit)

    def _resolve_provider_and_model(self) -> Tuple[BaseModelProvider, str, bool]:
        if self._provider_registry is not None:
            pname, mname = self._provider_registry.resolve_llm(
                provider=self.llm_provider, model=self.llm_model
            )
            return self._provider_registry.get(pname), mname, False

        if self.llm_provider == "gemini":
            return (
                GeminiProvider(api_key=self._api_key),
                self.llm_model,
                True,
            )
        return (
            OpenAIProvider(
                api_key=self._api_key,
                base_url=self._base_url,
                client=self._client,
            ),
            self.llm_model,
            True,
        )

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

    def _split_atomic(self, text: str, max_len: int) -> List[Tuple[str, str]]:
        """Recursively split text into `(atom, preferred_separator)` pairs keeping code blocks intact."""
        stripped = text.strip()
        if not stripped:
            return []
        if self._measure(stripped) <= max_len:
            return [(stripped, "\n\n")]

        # Protect fenced code blocks from being sliced at inner newlines/spaces
        if "```" in stripped or "~~~" in stripped:
            fence_parts = [
                p.strip() for p in _FENCED_CODE_RE.split(stripped) if p and p.strip()
            ]
            if len(fence_parts) > 1:
                segments: List[Tuple[str, str]] = []
                for part in fence_parts:
                    if (
                        (part.startswith("```") or part.startswith("~~~"))
                        and self._measure(part) <= max_len
                    ):
                        segments.append((part, "\n\n"))
                    elif self._measure(part) <= max_len:
                        segments.append((part, "\n\n"))
                    else:
                        segments.extend(self._split_plain_atomic(part, max_len))
                return segments

        return self._split_plain_atomic(stripped, max_len)

    def _split_plain_atomic(
        self, stripped: str, max_len: int, default_sep: str = "\n\n"
    ) -> List[Tuple[str, str]]:
        if self._measure(stripped) <= max_len:
            return [(stripped, default_sep)]

        split_patterns = [
            (r"(?=\n#{1,6}\s+)", "\n\n"),
            (r"\n\n+", "\n\n"),
            (r"\n", "\n"),
            (r"(?<=[.!?])\s+", " "),
            (r"\s+", " "),
        ]

        for pattern, sep in split_patterns:
            parts = [p.strip() for p in re.split(pattern, stripped) if p and p.strip()]
            if len(parts) > 1:
                segments: List[Tuple[str, str]] = []
                for idx, part in enumerate(parts):
                    part_sep = default_sep if idx == 0 else sep
                    if self._measure(part) <= max_len:
                        segments.append((part, part_sep))
                    else:
                        segments.extend(
                            self._split_plain_atomic(part, max_len, default_sep=part_sep)
                        )
                return segments

        # Hard slice when a single unbroken token exceeds max_len
        if self.size_unit == "tokens" and self._tiktoken_enc is not None:
            tok_ids = self._tiktoken_enc.encode(stripped)
            pieces: List[Tuple[str, str]] = []
            for idx, start in enumerate(range(0, len(tok_ids), max_len)):
                piece = self._tiktoken_enc.decode(tok_ids[start : start + max_len])
                if piece:
                    pieces.append((piece, " " if idx > 0 else default_sep))
            if pieces:
                return pieces

        slices: List[Tuple[str, str]] = []
        pos = 0
        total = len(stripped)
        while pos < total:
            lo = 1
            hi = min(total - pos, max_len if self.size_unit == "chars" else max_len * 4)
            if self._measure(stripped[pos : pos + hi]) <= max_len:
                end = pos + hi
            else:
                best = 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if self._measure(stripped[pos : pos + mid]) <= max_len:
                        best = mid
                        lo = mid + 1
                    else:
                        hi = mid - 1
                end = pos + best
            slices.append((stripped[pos:end], " " if pos > 0 else default_sep))
            pos = end
        return slices

    def _build_overlap_tail(self, chunk_text: str, target_overlap: int) -> str:
        """Select trailing complete sentences or lines up to target_overlap units."""
        if target_overlap <= 0 or not chunk_text:
            return ""
        stripped = chunk_text.strip()
        # Avoid carving half-closed code fences into overlap prefixes
        if stripped.count("```") % 2 != 0 or stripped.endswith("```"):
            return ""
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", stripped)
            if s and s.strip()
        ]
        if len(sentences) > 1:
            picked: List[str] = []
            acc = 0
            for sent in reversed(sentences):
                sent_len = self._measure(sent)
                if picked and acc + sent_len + 1 > target_overlap:
                    break
                if sent_len <= target_overlap:
                    picked.append(sent)
                    acc += sent_len + 1
                else:
                    break
            if picked:
                candidate = " ".join(reversed(picked)).strip()
                if "```" not in candidate:
                    return candidate

        words = stripped.split()
        if len(words) > 1:
            picked_w: List[str] = []
            acc_w = 0
            for w in reversed(words):
                w_len = self._measure(w)
                if picked_w and acc_w + w_len + 1 > target_overlap:
                    break
                if w_len <= target_overlap:
                    picked_w.append(w)
                    acc_w += w_len + 1
                else:
                    break
            if picked_w:
                candidate_w = " ".join(reversed(picked_w)).strip()
                if "```" not in candidate_w:
                    return candidate_w

        return ""

    def chunk_recursive(
        self, text: str, max_size: Optional[int] = None, overlap: Optional[int] = None
    ) -> List[str]:
        """Deterministic structure- and sentence-aware chunking with clean boundary overlap."""
        if not text or not text.strip():
            return []

        target_size = max_size or self.chunk_size
        target_overlap = self.chunk_overlap if overlap is None else overlap
        target_overlap = min(target_overlap, max(0, target_size - 1))

        cleaned = text.strip()
        if self._measure(cleaned) <= target_size:
            return [cleaned]

        atoms = self._split_atomic(cleaned, target_size)
        chunks: List[str] = []
        current_parts: List[Tuple[str, str]] = []
        current_core_start = 0
        current_text = ""

        def _join(parts: List[Tuple[str, str]]) -> str:
            if not parts:
                return ""
            out = [parts[0][0]]
            for txt, sep in parts[1:]:
                out.append(sep)
                out.append(txt)
            return "".join(out).strip()

        for atom, sep in atoms:
            eff_sep = sep if sep else " "
            candidate = (
                f"{current_text}{sep}{atom}" if current_parts else atom
            )
            if current_parts and self._measure(candidate) > target_size:
                chunk_text = current_text.strip()
                if chunk_text:
                    chunks.append(chunk_text)

                tail = self._build_overlap_tail(chunk_text, target_overlap)
                if tail:
                    with_tail = f"{tail}{eff_sep}{atom}"
                    if self._measure(with_tail) <= target_size:
                        current_parts = [(tail, "\n\n"), (atom, eff_sep)]
                        current_core_start = 1
                        current_text = with_tail
                        continue
                current_parts = [(atom, "\n\n")]
                current_core_start = 0
                current_text = atom
            else:
                current_parts.append((atom, sep))
                current_text = candidate

        if current_parts:
            final_chunk = _join(current_parts)
            core_only = _join(current_parts[current_core_start:])
            if final_chunk:
                if (
                    chunks
                    and core_only
                    and self._measure(final_chunk) < self.min_chunk_size
                    and self._measure(f"{chunks[-1]}\n\n{core_only}")
                    <= int(target_size * 1.25)
                ):
                    chunks[-1] = f"{chunks[-1]}\n\n{core_only}"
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

    async def _chunk_window_with_llm(
        self,
        window_text: str,
        *,
        provider: Optional[BaseModelProvider] = None,
        model_name: Optional[str] = None,
        max_retries: int = 3,
    ) -> List[str]:
        """Chunk a single text window with the configured LLM provider, falling back to recursive on failure."""
        owns_provider = False
        if provider is None or model_name is None:
            provider, model_name, owns_provider = self._resolve_provider_and_model()

        prompt = CHUNKING_PROMPT.format(
            chunk_size=self.chunk_size,
            min_chunk_size=self.min_chunk_size,
            chunk_overlap=self.chunk_overlap,
            text=window_text,
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert at intelligently chunking documents while preserving "
                    "semantic meaning and context. Return ONLY valid JSON."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        try:
            for attempt in range(max_retries):
                try:
                    content, _usage = await provider.chat_complete(
                        model=model_name,
                        messages=messages,
                        temperature=0.3,
                        json_mode=True,
                    )
                    return self._parse_llm_json(content.strip())
                except Exception as exc:
                    logger.warning(
                        "LLM chunking attempt %d/%d failed: %s",
                        attempt + 1,
                        max_retries,
                        exc,
                    )
        finally:
            if owns_provider:
                await provider.close()

        logger.info("Falling back to recursive chunking for window")
        return self.chunk_recursive(window_text)

    async def chunk_llm(self, text: str) -> List[str]:
        """Split document using LLM semantic chunking, windowing oversized docs."""
        if not text or not text.strip():
            return []

        llm_window = (
            max(3000, self.chunk_size * 2)
            if self.size_unit == "tokens"
            else max(_MAX_LLM_WINDOW_CHARS, self.chunk_size * 2)
        )
        windows = self.chunk_recursive(
            text,
            max_size=llm_window,
            overlap=self.chunk_overlap,
        )
        provider, model_name, owns_provider = self._resolve_provider_and_model()
        all_chunks: List[str] = []
        try:
            for window in windows:
                all_chunks.extend(
                    await self._chunk_window_with_llm(
                        window, provider=provider, model_name=model_name
                    )
                )
        finally:
            if owns_provider:
                await provider.close()
        return all_chunks

    def _chunk_blocks_recursive(
        self, blocks: Sequence["ExtractedBlock"]
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """Group and split structural blocks while preserving page & section provenance."""
        # Expand oversized blocks into sub-pieces retaining original block provenance
        atomic_units: List[Tuple[str, Optional[int], Optional[str], str]] = []
        for blk in blocks:
            txt = (blk.text or "").strip()
            if not txt:
                continue
            if self._measure(txt) <= self.chunk_size:
                atomic_units.append(
                    (txt, blk.page_number, blk.section_path, blk.block_type)
                )
            else:
                for piece in self.chunk_recursive(txt):
                    atomic_units.append(
                        (piece, blk.page_number, blk.section_path, blk.block_type)
                    )

        if not atomic_units:
            return []

        chunks: List[Tuple[str, Dict[str, Any]]] = []
        cur_items: List[Tuple[str, Optional[int], Optional[str], str]] = []
        cur_has_overlap = False

        def _flush(items: List[Tuple[str, Optional[int], Optional[str], str]]) -> None:
            combined = "\n\n".join(it[0] for it in items).strip()
            if not combined:
                return
            pages = sorted({it[1] for it in items if it[1] is not None})
            sections = [it[2] for it in items if it[2]]
            types = sorted({it[3] for it in items if it[3]})
            prov: Dict[str, Any] = {}
            if pages:
                prov["page_number"] = pages[0]
                if len(pages) > 1:
                    prov["page_numbers"] = pages
            if sections:
                prov["section_path"] = sections[0]
            if types:
                prov["block_types"] = types
            chunks.append((combined, prov))

        for unit in atomic_units:
            u_text, u_page, u_sec, u_type = unit
            cur_has_only_heading = (
                len(cur_items) == 1 and cur_items[0][3] == "heading"
            )
            cur_combined_len = (
                self._measure("\n\n".join(it[0] for it in cur_items)) if cur_items else 0
            )
            cand_len = (
                self._measure("\n\n".join([it[0] for it in cur_items] + [u_text]))
                if cur_items
                else self._measure(u_text)
            )
            would_exceed = bool(cur_items) and (cand_len > self.chunk_size)
            section_changed = (
                bool(cur_items)
                and not cur_has_only_heading
                and u_type == "heading"
                and cur_combined_len >= self.min_chunk_size
            )

            if would_exceed or section_changed:
                prev_page = cur_items[-1][1]
                prev_sec = cur_items[-1][2]
                _flush(cur_items)
                prev_text = chunks[-1][0]
                tail = self._build_overlap_tail(prev_text, self.chunk_overlap)
                same_context = (prev_page == u_page) and (prev_sec == u_sec)
                if (
                    tail
                    and same_context
                    and u_type not in ("heading", "table", "code")
                    and self._measure(f"{tail}\n\n{u_text}") <= self.chunk_size
                ):
                    cur_items = [(tail, prev_page, prev_sec, "text"), unit]
                    cur_has_overlap = True
                else:
                    cur_items = [unit]
                    cur_has_overlap = False
            else:
                cur_items.append(unit)

        if cur_items:
            core_items = cur_items[1:] if cur_has_overlap and len(cur_items) > 1 else cur_items
            core_text = "\n\n".join(it[0] for it in core_items).strip()
            _flush(cur_items)
            if len(chunks) >= 2 and core_text:
                last_text, last_prov = chunks[-1]
                prev_text, prev_prov = chunks[-2]
                if (
                    self._measure(last_text) < self.min_chunk_size
                    and self._measure(f"{prev_text}\n\n{core_text}")
                    <= int(self.chunk_size * 1.25)
                ):
                    merged_prov = dict(prev_prov)
                    if "page_number" in last_prov:
                        pages = sorted(
                            set(prev_prov.get("page_numbers") or ([prev_prov["page_number"]] if "page_number" in prev_prov else []))
                            | set(last_prov.get("page_numbers") or [last_prov["page_number"]])
                        )
                        merged_prov["page_number"] = pages[0]
                        if len(pages) > 1:
                            merged_prov["page_numbers"] = pages
                    if "section_path" not in merged_prov and "section_path" in last_prov:
                        merged_prov["section_path"] = last_prov["section_path"]
                    if last_prov.get("block_types") or prev_prov.get("block_types"):
                        merged_prov["block_types"] = sorted(
                            set(prev_prov.get("block_types") or [])
                            | set(last_prov.get("block_types") or [])
                        )
                    chunks[-2] = (f"{prev_text}\n\n{core_text}", merged_prov)
                    chunks.pop()

        return chunks

    async def chunk_document(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        strategy: Optional[str] = None,
        blocks: Optional[Sequence["ExtractedBlock"]] = None,
    ) -> List[Dict[str, Any]]:
        """Chunk text (or structured ExtractedBlocks) and return chunk dicts with metadata."""
        if (not text or not text.strip()) and not blocks:
            return []

        chosen_strategy = strategy or self.strategy
        if chosen_strategy not in ("recursive", "llm"):
            raise ValidationError("strategy must be 'recursive' or 'llm'")

        eff_text = (
            text
            if (text and text.strip())
            else "\n\n".join(b.text for b in (blocks or []) if b.text and b.text.strip())
        )
        is_md = bool(
            metadata and metadata.get("file_type") in ("md", "markdown")
        ) or self.is_markdown(eff_text)

        chunk_entries: List[Tuple[str, Dict[str, Any]]]
        if chosen_strategy == "llm":
            llm_chunks = await self.chunk_llm(eff_text)
            chunk_entries = [(c, {}) for c in llm_chunks]
        elif blocks:
            chunk_entries = self._chunk_blocks_recursive(blocks)
        else:
            rec_chunks = self.chunk_recursive(eff_text)
            chunk_entries = [(c, {}) for c in rec_chunks]

        logger.debug(
            "Chunked text (%d chars) into %d chunk(s) using strategy=%s",
            len(text),
            len(chunk_entries),
            chosen_strategy,
        )

        result: List[Dict[str, Any]] = []
        for idx, (chunk_text, prov_meta) in enumerate(chunk_entries):
            chunk_meta: Dict[str, Any] = {
                "chunk_index": idx,
                "chunk_size": len(chunk_text),
                "word_count": len(chunk_text.split()),
                "char_count": len(chunk_text),
                "is_markdown": is_md,
                "chunking_method": chosen_strategy,
                **prov_meta,
            }
            if metadata:
                chunk_meta.update(metadata)
            result.append({"text": chunk_text, "metadata": chunk_meta})

        return result
