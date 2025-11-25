"""Text chunking service that uses OpenAI LLM for intelligent document chunking."""

import json
import logging
import os
import re
from typing import Dict, List, Optional

from openai import OpenAI

from app.constants import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LLM_MODEL,
    DEFAULT_MIN_CHUNK_SIZE,
)
from app.prompts import CHUNKING_PROMPT

logger = logging.getLogger(__name__)

"""
LLM-Based Chunking Logic:

This service uses OpenAI's LLM to intelligently chunk documents while preserving:
- Semantic meaning and context
- Document structure (headers, sections, paragraphs)
- Markdown formatting (when applicable)
- Natural language boundaries

The LLM is instructed to:
1. Split at natural semantic boundaries (sections, topics, paragraphs)
2. Maintain context within each chunk
3. Respect size constraints (chunk_size, min_chunk_size)
4. Create overlaps at natural boundaries (chunk_overlap)
5. Preserve markdown structure when present

Fallback: If LLM chunking fails, falls back to simple sentence-aware splitting.
"""


class ChunkingService:
    """Service for splitting text into chunks using OpenAI LLM for intelligent chunking."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        min_chunk_size: int = DEFAULT_MIN_CHUNK_SIZE,
        llm_model: str = DEFAULT_LLM_MODEL,
        api_key: Optional[str] = None,
    ):
        """
        Initialize the chunking service.

        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
            min_chunk_size: Minimum size of a chunk (chunks smaller than this will be merged)
            llm_model: OpenAI model to use for intelligent chunking
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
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
        self.llm_model = llm_model

        # Initialize OpenAI client
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        self.client = OpenAI(api_key=api_key)

    def _parse_llm_json_response(self, result_text: str) -> List[str]:
        """
        Parse LLM JSON response with multiple strategies.

        Args:
            result_text: Raw LLM response text

        Returns:
            List of chunk strings

        Raises:
            ValueError: If parsing fails
        """
        # Strategy 1: Remove markdown code blocks if present
        cleaned_text = result_text
        if "```" in cleaned_text:
            # Remove markdown code block markers
            cleaned_text = re.sub(r"^```(?:json)?\s*\n", "", cleaned_text)
            cleaned_text = re.sub(r"\n```\s*$", "", cleaned_text)

        # Strategy 2: Try parsing as JSON
        try:
            data = json.loads(cleaned_text)

            # Handle different response formats
            if isinstance(data, list):
                # Direct array of chunks
                chunks = data
            elif isinstance(data, dict):
                # Object with chunks key
                if "chunks" in data:
                    chunks = data["chunks"]
                else:
                    # Maybe the dict values are the chunks?
                    raise ValueError("JSON object doesn't have 'chunks' key")
            else:
                raise ValueError(f"Unexpected JSON type: {type(data)}")

            # Validate chunks are strings
            if not isinstance(chunks, list):
                raise ValueError("Chunks is not a list")

            valid_chunks = [
                chunk.strip()
                for chunk in chunks
                if isinstance(chunk, str) and chunk.strip()
            ]

            if not valid_chunks:
                raise ValueError("No valid chunks found in response")

            return valid_chunks

        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error: {e}")
            logger.debug(f"Problematic text (first 1000 chars): {cleaned_text[:1000]}")
            raise ValueError(f"Failed to parse JSON: {e}")

    def _chunk_with_llm(self, text: str, max_retries: int = 3) -> List[str]:
        """
        Use OpenAI LLM to intelligently chunk the text.

        Args:
            text: Text to chunk
            max_retries: Maximum number of retry attempts

        Returns:
            List of text chunks
        """
        try:
            # Prepare the prompt with chunking parameters
            prompt = CHUNKING_PROMPT.format(
                chunk_size=self.chunk_size,
                min_chunk_size=self.min_chunk_size,
                chunk_overlap=self.chunk_overlap,
                text=text,
            )

            # Call OpenAI API
            for attempt in range(max_retries):
                try:
                    # Prepare API parameters
                    api_params = {
                        "model": self.llm_model,
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are an expert at intelligently chunking documents while preserving semantic meaning and context. You MUST return valid JSON with properly escaped strings.",
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.3,  # Lower temperature for more consistent chunking
                    }

                    # Add JSON mode for supported models
                    if "gpt-4" in self.llm_model or "gpt-3.5" in self.llm_model:
                        api_params["response_format"] = {"type": "json_object"}

                    response = self.client.chat.completions.create(**api_params)

                    result_text = response.choices[0].message.content.strip()

                    # Log the response for debugging
                    logger.debug(f"LLM response (first 500 chars): {result_text[:500]}")

                    # Parse the JSON response
                    try:
                        valid_chunks = self._parse_llm_json_response(result_text)
                        logger.info(
                            f"LLM successfully chunked text into {len(valid_chunks)} chunks"
                        )
                        return valid_chunks

                    except ValueError as e:
                        logger.warning(
                            f"Failed to parse LLM response (attempt {attempt + 1}/{max_retries}): {e}"
                        )
                        if attempt < max_retries - 1:
                            logger.info("Retrying with a fresh request...")
                            continue
                        else:
                            logger.error(
                                f"All {max_retries} attempts failed, falling back to simple chunking"
                            )
                            raise

                except Exception as e:
                    if attempt < max_retries - 1:
                        logger.warning(
                            f"LLM chunking attempt {attempt + 1} failed: {e}, retrying..."
                        )
                        continue
                    else:
                        raise

        except Exception as e:
            logger.error(f"LLM chunking failed after {max_retries} attempts: {e}")
            logger.info("Falling back to simple chunking")
            return self._fallback_chunk(text)

    def _fallback_chunk(self, text: str) -> List[str]:
        """
        Simple fallback chunking method if LLM fails.
        Splits text into chunks of approximately chunk_size with overlap.
        """
        if not text or not text.strip():
            return []

        chunks = []
        text = text.strip()
        start = 0

        while start < len(text):
            # Get chunk of max size
            end = start + self.chunk_size
            if end >= len(text):
                chunks.append(text[start:].strip())
                break

            # Find best break point (prefer sentence boundaries)
            chunk_text = text[start:end]

            # Try to find sentence boundary
            sentence_breaks = [m.end() for m in re.finditer(r"[.!?]\s+", chunk_text)]
            if sentence_breaks:
                # Use last sentence boundary
                end = start + sentence_breaks[-1]
            else:
                # Fall back to word boundary
                last_space = chunk_text.rfind(" ")
                if last_space > 0:
                    end = start + last_space

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # Move to next chunk with overlap
            start = end - self.chunk_overlap if self.chunk_overlap > 0 else end

        return chunks

    def _is_markdown_content(self, text: str) -> bool:
        """
        Detect if text appears to be markdown formatted.

        Returns True if text contains markdown patterns like headers, lists, or code blocks.
        """
        if not text:
            return False

        # Check for markdown headers
        if re.search(r"^#{1,6}\s+.+", text, re.MULTILINE):
            return True

        # Check for markdown lists
        if re.search(r"^[\*\-\+]\s+.+", text, re.MULTILINE):
            return True

        # Check for numbered lists
        if re.search(r"^\d+\.\s+.+", text, re.MULTILINE):
            return True

        # Check for code blocks
        if "```" in text or re.search(r"^    .+", text, re.MULTILINE):
            return True

        return False

    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into chunks using OpenAI LLM for intelligent chunking.

        Args:
            text: Text to chunk

        Returns:
            List of text chunks
        """
        if not text or not text.strip():
            return []

        # Use LLM for intelligent chunking
        return self._chunk_with_llm(text)

    def chunk_markdown_text(self, text: str) -> List[str]:
        """
        Split markdown text into chunks using OpenAI LLM.
        LLM will automatically handle markdown structure preservation.

        Args:
            text: Markdown text to chunk

        Returns:
            List of text chunks
        """
        if not text or not text.strip():
            return []

        # LLM is markdown-aware and will preserve structure
        return self._chunk_with_llm(text)

    def chunk_document(self, text: str, metadata: Dict = None) -> List[Dict]:
        """
        Chunk a document using OpenAI LLM and return chunks with metadata.

        LLM automatically detects and preserves document structure.

        Args:
            text: Document text to chunk
            metadata: Optional metadata to include with each chunk

        Returns:
            List of dictionaries with chunk text and metadata
        """
        # Detect if this is markdown content for metadata purposes
        is_markdown = self._is_markdown_content(text)

        # Also check metadata for file type hint
        if metadata and metadata.get("file_type") in ["md", "markdown"]:
            is_markdown = True

        # Use LLM-based chunking (works for both markdown and plain text)
        logger.info(
            f"Using LLM-based chunking for {'markdown' if is_markdown else 'plain text'} content"
        )
        chunks = self._chunk_with_llm(text)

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
                "is_markdown": is_markdown,
                "chunking_method": "llm",
            }
            if metadata:
                chunk_metadata.update(metadata)

            result.append({"text": chunk_text, "metadata": chunk_metadata})

        logger.info(
            f"LLM created {len(result)} chunks from document (avg size: {sum(len(c['text']) for c in result) / len(result):.0f} chars)"
        )
        return result
