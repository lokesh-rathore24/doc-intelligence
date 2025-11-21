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
        """
        Normalize text while preserving structure.

        Args:
            text: Raw text to normalize

        Returns:
            Normalized text
        """
        # Replace multiple whitespace with single space, but preserve newlines for paragraphs
        text = re.sub(r"[ \t]+", " ", text)
        # Normalize newlines (keep double newlines as paragraph breaks)
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove leading/trailing whitespace
        return text.strip()

    def _split_into_paragraphs(self, text: str) -> List[str]:
        """
        Split text into paragraphs while preserving structure.

        Args:
            text: Text to split

        Returns:
            List of paragraphs
        """
        # Split by double newlines or single newline followed by capital letter (likely new paragraph)
        paragraphs = re.split(r"\n\s*\n+", text)

        # Also split on single newline if followed by what looks like a new paragraph
        # (capital letter, number, or bullet point)
        refined_paragraphs = []
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Check if paragraph contains multiple logical sections
            # Split on newline followed by capital letter or number (likely new section)
            sub_paras = re.split(r"\n(?=[A-Z0-9•\-\*])", para)
            refined_paragraphs.extend([p.strip() for p in sub_paras if p.strip()])

        return refined_paragraphs

    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences, handling edge cases.

        Args:
            text: Text to split

        Returns:
            List of sentences
        """
        # Pattern to split sentences, but avoid splitting on:
        # - Abbreviations (Mr., Dr., etc.)
        # - Decimals (3.14)
        # - URLs (www.example.com)
        # - Email addresses

        # Common abbreviations that shouldn't end sentences
        abbreviations = r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|Inc|Ltd|Corp|Co|etc|vs|e\.g|i\.e|cf|al|et|al)\b\."

        # Replace abbreviations temporarily
        text = re.sub(
            abbreviations, lambda m: m.group(0).replace(".", "<ABBREV>"), text
        )

        # Split on sentence endings
        sentences = re.split(r"([.!?]+[\s\n]+)", text)

        # Recombine sentences with their punctuation
        combined = []
        for i in range(0, len(sentences) - 1, 2):
            if i + 1 < len(sentences):
                sent = sentences[i] + sentences[i + 1]
            else:
                sent = sentences[i]
            # Restore abbreviations
            sent = sent.replace("<ABBREV>", ".")
            combined.append(sent.strip())

        if len(sentences) % 2 == 1:
            sent = sentences[-1].replace("<ABBREV>", ".")
            if sent.strip():
                combined.append(sent.strip())

        return [s for s in combined if s]

    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into chunks preserving sentence and paragraph boundaries.

        Args:
            text: Text to chunk

        Returns:
            List of text chunks
        """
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

            # If paragraph alone exceeds chunk size, split it by sentences
            if len(para) > self.chunk_size:
                # Process current chunk first if it exists
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""

                # Split large paragraph by sentences
                sentences = self._split_into_sentences(para)
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue

                    # If adding sentence would exceed chunk size
                    if (
                        current_chunk
                        and len(current_chunk) + len(sentence) + 1 > self.chunk_size
                    ):
                        chunks.append(current_chunk.strip())

                        # Start new chunk with overlap
                        if self.chunk_overlap > 0 and chunks:
                            overlap_text = self._get_overlap_text(
                                chunks[-1], self.chunk_overlap
                            )
                            current_chunk = (
                                overlap_text + " " + sentence
                                if overlap_text
                                else sentence
                            )
                        else:
                            current_chunk = sentence
                    else:
                        # Add sentence to current chunk
                        current_chunk = (
                            current_chunk + " " + sentence
                            if current_chunk
                            else sentence
                        )
            else:
                # Check if adding this paragraph would exceed chunk size
                if (
                    current_chunk
                    and len(current_chunk) + len(para) + 2 > self.chunk_size
                ):
                    chunks.append(current_chunk.strip())

                    # Start new chunk with overlap
                    if self.chunk_overlap > 0 and chunks:
                        overlap_text = self._get_overlap_text(
                            chunks[-1], self.chunk_overlap
                        )
                        current_chunk = (
                            overlap_text + "\n\n" + para if overlap_text else para
                        )
                    else:
                        current_chunk = para
                else:
                    # Add paragraph to current chunk
                    if current_chunk:
                        current_chunk += "\n\n" + para
                    else:
                        current_chunk = para

        # Add final chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        # Merge small chunks and handle oversized chunks
        final_chunks = self._post_process_chunks(chunks)

        return final_chunks

    def _get_overlap_text(self, chunk: str, overlap_size: int) -> str:
        """
        Get overlap text from the end of a chunk, trying to preserve sentence boundaries.

        Args:
            chunk: Chunk to extract overlap from
            overlap_size: Desired overlap size in characters

        Returns:
            Overlap text
        """
        if len(chunk) <= overlap_size:
            return chunk

        # Get overlap portion
        overlap_text = chunk[-overlap_size:]

        # Try to start at sentence boundary
        sentences = self._split_into_sentences(overlap_text)
        if len(sentences) > 1:
            # Use last complete sentence(s) from overlap
            # Take last 1-2 sentences depending on size
            if len(sentences[-1]) < overlap_size * 0.3:
                # Last sentence is short, include previous one too
                overlap_text = (
                    " ".join(sentences[-2:]) if len(sentences) >= 2 else sentences[-1]
                )
            else:
                overlap_text = sentences[-1]

        return overlap_text.strip()

    def _post_process_chunks(self, chunks: List[str]) -> List[str]:
        """
        Post-process chunks: merge small ones, split large ones.

        Args:
            chunks: List of chunks to process

        Returns:
            Processed chunks
        """
        if not chunks:
            return []

        final_chunks = []
        i = 0

        while i < len(chunks):
            chunk = chunks[i]

            # If chunk is too small, try to merge with next chunk
            if len(chunk) < self.min_chunk_size and i < len(chunks) - 1:
                next_chunk = chunks[i + 1]
                merged = chunk + "\n\n" + next_chunk

                # If merged chunk is still within limits, merge them
                if len(merged) <= self.chunk_size:
                    final_chunks.append(merged.strip())
                    i += 2  # Skip next chunk as it's merged
                    continue
                else:
                    # Can't merge, just add current chunk
                    final_chunks.append(chunk.strip())
                    i += 1
            # If chunk is too large, split it
            elif len(chunk) > self.chunk_size:
                sub_chunks = self._hard_split(chunk)
                final_chunks.extend(sub_chunks)
                i += 1
            else:
                # Chunk is good size
                final_chunks.append(chunk.strip())
                i += 1

        return [c for c in final_chunks if c.strip()]

    def _hard_split(self, text: str) -> List[str]:
        """
        Hard split text when it exceeds chunk size even after sentence/paragraph splitting.

        Args:
            text: Text to split

        Returns:
            List of text chunks
        """
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            if end >= len(text):
                chunks.append(text[start:].strip())
                break

            # Try to break at word boundary or sentence boundary
            # Look backwards for good break point
            best_break = end
            for i in range(end, max(start, end - 200), -1):
                if text[i] in ["\n", ".", "!", "?"]:
                    # Prefer sentence boundary
                    best_break = i + 1
                    break
                elif text[i] in [" ", "\t"]:
                    # Word boundary
                    best_break = i + 1
                    # Continue looking for sentence boundary
                    continue

            chunk = text[start:best_break].strip()
            if chunk:
                chunks.append(chunk)

            # Move start with overlap
            if self.chunk_overlap > 0:
                overlap_start = max(start, best_break - self.chunk_overlap)
                # Try to start overlap at word boundary
                for i in range(overlap_start, best_break):
                    if text[i] in [" ", "\n", "\t"]:
                        start = i + 1
                        break
                else:
                    start = overlap_start
            else:
                start = best_break

        return chunks

    def chunk_document(self, text: str, metadata: Dict = None) -> List[Dict]:
        """
        Chunk a document and return chunks with metadata.

        Args:
            text: Document text to chunk
            metadata: Optional metadata to attach to each chunk

        Returns:
            List of chunk dictionaries with text and metadata
        """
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


"""
Chunking logic:

    - first we split by paragraphs for better context preservation
    - then we split by sentences for better sentence boundaries
    - then we split by words for better word boundaries
    - then we split by characters for better character boundaries
    - then we merge small chunks and handle oversized chunks
    - then we return the chunks

    - we also add metadata to each chunk
    - we also add the chunk index to each chunk
    - we also add the chunk size to each chunk
    - we also add the word count to each chunk
    - we also add the char count to each chunk
    """
