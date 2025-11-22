"""Text chunking service that splits documents into overlapping chunks while preserving structure."""

import logging
import re
from typing import Dict, List

from app.constants import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_CHUNK_SIZE,
)

logger = logging.getLogger(__name__)

"""
Chunking Logic Flow:

1. TEXT NORMALIZATION:
   - Remove extra whitespace and tabs (replace with single space)
2. PARAGRAPH SPLITTING:
   - Split text by single newlines (\n) to create paragraphs

3. CHUNK BUILDING:
   For each paragraph:

   3.1. LARGE PARAGRAPH HANDLING (if paragraph > chunk_size):
        - Split paragraph into sentences using [.!?]+\\s+ pattern
        - For each sentence:
          * Check if adding sentence would exceed chunk_size
          * If yes: save current chunk, start new chunk with overlap
          * If no: add sentence to current chunk with space separator

   3.2. NORMAL PARAGRAPH HANDLING (if paragraph <= chunk_size):
        - Check if adding paragraph would exceed chunk_size
        - If yes: save current chunk, start new chunk with overlap
        - If no: add paragraph to current chunk with \n\n separator

4. OVERLAP MANAGEMENT:
   - When starting new chunk, get overlap_size characters from previous chunk
   - Add overlap text to new chunk with appropriate separator
   - Use space separator for single words, \n\n for paragraphs

5. POST-PROCESSING:
   - Merge small chunks (< min_chunk_size) with next chunk if possible
   - Split oversized chunks (> chunk_size) using hard split
   - Hard split finds word boundaries (spaces) as break points
   - Apply overlap when hard splitting

Result: List of text chunks with proper boundaries and overlap
"""


class ChunkingService:
    """Service for splitting text into chunks with overlap, preserving document structure."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        min_chunk_size: int = DEFAULT_MIN_CHUNK_SIZE,
    ):
        """
        Initialize the chunking service.

        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
            min_chunk_size: Minimum size of a chunk (chunks smaller than this will be merged)
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        if min_chunk_size < 0:
            raise ValueError("min_chunk_size must be non-negative")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def _normalize_text(self, text: str) -> str:
        # Replace multiple whitespace with single space, but preserve newlines for paragraphs
        text = re.sub(r"[ \t]+", " ", text)
        # Normalize newlines (keep double newlines as paragraph breaks)
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove leading/trailing whitespace
        return text.strip()

    def _split_into_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs by single newlines."""
        return [p.strip() for p in text.split("\n") if p.strip()] if text else []

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        if not text:
            return []

        # Simple sentence splitting on periods, exclamation marks, and question marks
        # followed by whitespace or end of string
        sentences = re.split(r"[.!?]+\s+", text)

        # Clean up and filter out empty sentences
        result = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                result.append(sentence)

        return result

    def _add_current_chunk_if_exists(
        self, chunks: List[str], current_chunk: str
    ) -> None:
        """Add current chunk to chunks list if it has content."""
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

    def _process_large_paragraph(
        self, para: str, chunks: List[str], current_chunk: str
    ) -> str:
        """Process a paragraph that's too large for a single chunk."""
        sentences = self._split_into_sentences(para)

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            # Check if adding sentence would exceed chunk size
            would_exceed_size = (
                current_chunk
                and len(current_chunk) + len(sentence) + 1 > self.chunk_size
            )

            if would_exceed_size:
                chunks.append(current_chunk.strip())
                current_chunk = self._start_new_chunk_with_overlap(chunks, sentence)
            else:
                current_chunk = self._add_text_to_chunk(current_chunk, sentence, " ")

        return current_chunk

    def _process_normal_paragraph(
        self, para: str, chunks: List[str], current_chunk: str
    ) -> str:
        """Process a normal-sized paragraph."""
        # Check if adding paragraph would exceed chunk size
        would_exceed_size = (
            current_chunk and len(current_chunk) + len(para) + 2 > self.chunk_size
        )

        if would_exceed_size:
            chunks.append(current_chunk.strip())
            return self._start_new_chunk_with_overlap(chunks, para)
        else:
            return self._add_text_to_chunk(current_chunk, para, "\n\n")

    def _start_new_chunk_with_overlap(self, chunks: List[str], new_text: str) -> str:
        """Start a new chunk with overlap from previous chunk if configured."""
        if self.chunk_overlap > 0 and chunks:
            overlap_text = self._get_overlap_text(chunks[-1], self.chunk_overlap)
            # If overlap text is found, add it to the new text with a separator
            # The separator is a space if the new text is a single word, otherwise double newline
            if overlap_text:
                separator = " " if len(new_text.split()) == 1 else "\n\n"
                return overlap_text + separator + new_text
        return new_text

    def _add_text_to_chunk(
        self, current_chunk: str, new_text: str, separator: str
    ) -> str:
        """Add text to current chunk with appropriate separator."""
        if current_chunk:
            return current_chunk + separator + new_text
        return new_text

    def _get_overlap_text(self, chunk: str, overlap_size: int) -> str:
        """Get overlap text from the end of a chunk."""
        if len(chunk) <= overlap_size:
            return chunk
        return chunk[-overlap_size:].strip()

    def _post_process_chunks(self, chunks: List[str]) -> List[str]:
        """Post-process chunks: merge small ones, split large ones."""
        if not chunks:
            return []

        result = []
        i = 0

        while i < len(chunks):
            chunk = chunks[i].strip()
            if not chunk:
                i += 1
                continue

            # If chunk is too large, split it
            if len(chunk) > self.chunk_size:
                result.extend(self._hard_split(chunk))
                i += 1
            # If chunk is too small, try to merge with next chunk
            elif len(chunk) < self.min_chunk_size and i < len(chunks) - 1:
                next_chunk = chunks[i + 1].strip()
                merged = chunk + "\n\n" + next_chunk

                if len(merged) <= self.chunk_size:
                    result.append(merged)
                    i += 2  # Skip both chunks since we merged them
                else:
                    result.append(chunk)  # Can't merge, add as-is
                    i += 1
            else:
                result.append(chunk)
                i += 1

        return result

    def _hard_split(self, text: str) -> List[str]:
        """Split text when it's too large for a single chunk."""
        if len(text) <= self.chunk_size:
            return [text.strip()]

        chunks = []
        start = 0

        while start < len(text):
            # Get chunk of max size
            end = start + self.chunk_size
            if end >= len(text):
                chunks.append(text[start:].strip())
                break

            # Find best break point (prefer spaces)
            chunk_text = text[start:end]
            last_space = chunk_text.rfind(" ")
            if last_space > 0:
                end = start + last_space

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # Move to next chunk with overlap
            start = end - self.chunk_overlap if self.chunk_overlap > 0 else end

        return chunks

    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks preserving sentence and paragraph boundaries."""
        if not text or not text.strip():
            return []

        # Normalize text
        text = self._normalize_text(text)

        # First, try to split by paragraphs for better context preservation
        paragraphs = self._split_into_paragraphs(text)

        chunks = []
        current_chunk = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Handle large paragraphs by splitting into sentences
            if len(para) > self.chunk_size:
                self._add_current_chunk_if_exists(chunks, current_chunk)
                current_chunk = ""
                current_chunk = self._process_large_paragraph(
                    para, chunks, current_chunk
                )
            else:
                current_chunk = self._process_normal_paragraph(
                    para, chunks, current_chunk
                )
        self._add_current_chunk_if_exists(chunks, current_chunk)

        return self._post_process_chunks(chunks)

    def chunk_document(self, text: str, metadata: Dict = None) -> List[Dict]:
        """Chunk a document and return chunks with metadata."""
        chunks = self.chunk_text(text)

        if not chunks:
            logger.warning("No chunks created from document")
            return []

        result = []
        for idx, chunk_text in enumerate(chunks):
            # Calculate word count for better metadata
            word_count = len(chunk_text.split())

            chunk_metadata = {
                "chunk_index": idx,
                "chunk_size": len(chunk_text),
                "word_count": word_count,
                "char_count": len(chunk_text),
            }
            if metadata:
                chunk_metadata.update(metadata)

            result.append({"text": chunk_text, "metadata": chunk_metadata})

        logger.info(
            f"Created {len(result)} chunks from document (avg size: {sum(len(c['text']) for c in result) / len(result):.0f} chars)"
        )
        return result
