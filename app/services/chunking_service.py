import re
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class ChunkingService:
    """Service for splitting text into chunks with overlap."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the chunking service.

        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into chunks preserving sentence boundaries.

        Args:
            text: Text to chunk

        Returns:
            List of text chunks
        """
        if not text or not text.strip():
            return []

        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text.strip())

        # Split by sentences (period, exclamation, question mark followed by space or end)
        sentences = re.split(r'([.!?]\s+)', text)
        
        # Recombine sentences with their punctuation
        combined_sentences = []
        for i in range(0, len(sentences) - 1, 2):
            if i + 1 < len(sentences):
                combined_sentences.append(sentences[i] + sentences[i + 1])
            else:
                combined_sentences.append(sentences[i])
        if len(sentences) % 2 == 1:
            combined_sentences.append(sentences[-1])

        chunks = []
        current_chunk = ""
        
        for sentence in combined_sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            # If adding this sentence would exceed chunk size
            if current_chunk and len(current_chunk) + len(sentence) + 1 > self.chunk_size:
                # Save current chunk
                chunks.append(current_chunk.strip())
                
                # Start new chunk with overlap
                if self.chunk_overlap > 0 and chunks:
                    # Get last chunk and extract overlap portion
                    last_chunk = chunks[-1]
                    overlap_text = last_chunk[-self.chunk_overlap:] if len(last_chunk) > self.chunk_overlap else last_chunk
                    # Try to start overlap at sentence boundary
                    overlap_sentences = re.split(r'([.!?]\s+)', overlap_text)
                    if len(overlap_sentences) > 2:
                        # Use last complete sentence from overlap
                        overlap_text = "".join(overlap_sentences[-3:]) if len(overlap_sentences) >= 3 else overlap_text
                    current_chunk = overlap_text + " " + sentence
                else:
                    current_chunk = sentence
            else:
                # Add sentence to current chunk
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence

        # Add final chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        # If any chunk is still too large, split it further by paragraphs or hard split
        final_chunks = []
        for chunk in chunks:
            if len(chunk) <= self.chunk_size:
                final_chunks.append(chunk)
            else:
                # Hard split if still too large
                sub_chunks = self._hard_split(chunk)
                final_chunks.extend(sub_chunks)

        return final_chunks

    def _hard_split(self, text: str) -> List[str]:
        """
        Hard split text when it exceeds chunk size even after sentence splitting.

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
            
            # Try to break at word boundary
            if end < len(text):
                # Look backwards for space or newline
                for i in range(end, max(start, end - 100), -1):
                    if text[i] in [' ', '\n', '\t']:
                        end = i
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start with overlap
            start = end - self.chunk_overlap if self.chunk_overlap > 0 else end
        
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
        
        result = []
        for idx, chunk_text in enumerate(chunks):
            chunk_metadata = {
                "chunk_index": idx,
                "chunk_size": len(chunk_text),
            }
            if metadata:
                chunk_metadata.update(metadata)
            
            result.append({
                "text": chunk_text,
                "metadata": chunk_metadata
            })
        
        return result
