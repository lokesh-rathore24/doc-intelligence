"""Text extraction from uploaded bytes or files across supported document formats."""

from __future__ import annotations

import io
import logging
import mimetypes
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Dict, Set

import pdfplumber
import PyPDF2

from doc_intelligence.exceptions import ExtractionError, UnsupportedFileError

logger = logging.getLogger(__name__)

TEXT_EXTENSIONS: Set[str] = {
    ".md",
    ".markdown",
    ".txt",
    ".csv",
    ".json",
    ".log",
    ".rst",
    ".yaml",
    ".yml",
}
HTML_EXTENSIONS: Set[str] = {".html", ".htm"}
PDF_EXTENSIONS: Set[str] = {".pdf"}
DOCX_EXTENSIONS: Set[str] = {".docx"}

SUPPORTED_EXTENSIONS: Set[str] = (
    TEXT_EXTENSIONS | HTML_EXTENSIONS | PDF_EXTENSIONS | DOCX_EXTENSIONS
)


def infer_content_type(filename: str) -> str:
    """Infer MIME content type from a filename."""
    ext = Path(filename).suffix.lower()
    if ext in (".md", ".markdown"):
        return "text/markdown"
    mime_type, _ = mimetypes.guess_type(filename)
    return mime_type or "application/octet-stream"


class _HTMLTextParser(HTMLParser):
    """Lightweight HTML-to-text extractor skipping script/style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() in ("script", "style", "noscript"):
            self._skip_depth += 1
        elif tag.lower() in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


def _decode_bytes(data: bytes, filename: str) -> str:
    """Decode text bytes trying UTF-8 first, then latin-1."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = data.decode(encoding)
            if encoding == "latin-1":
                logger.warning("Used latin-1 fallback encoding for %s", filename)
            return text
        except UnicodeDecodeError:
            continue
    raise ExtractionError(f"Could not decode text content for '{filename}'")


def _extract_pdf_bytes(data: bytes, filename: str) -> str:
    """Extract text from PDF bytes using pdfplumber with PyPDF2 fallback."""
    try:
        parts = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                try:
                    page_text = page.extract_text()
                    if page_text and page_text.strip():
                        parts.append(page_text.strip())
                except Exception as exc:
                    logger.warning(
                        "pdfplumber failed on page %d of %s: %s",
                        page_num,
                        filename,
                        exc,
                    )
                finally:
                    # Release per-page layout/character caches promptly on large PDFs
                    if hasattr(page, "flush_cache"):
                        page.flush_cache()
                    if hasattr(page, "close"):
                        page.close()
        if parts:
            return "\n\n".join(parts)
    except Exception as exc:
        logger.warning("pdfplumber failed for %s (%s), trying PyPDF2", filename, exc)

    try:
        parts = []
        reader = PyPDF2.PdfReader(io.BytesIO(data))
        for page_num, page in enumerate(reader.pages, 1):
            try:
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    parts.append(page_text.strip())
            except Exception as exc:
                logger.warning(
                    "PyPDF2 failed on page %d of %s: %s", page_num, filename, exc
                )
        if parts:
            return "\n\n".join(parts)
    except Exception as exc:
        raise ExtractionError(f"Failed to extract text from PDF '{filename}': {exc}") from exc

    raise ExtractionError(f"No extractable text found in PDF '{filename}'")


def _extract_html_bytes(data: bytes, filename: str) -> str:
    """Extract readable text from HTML bytes."""
    raw = _decode_bytes(data, filename)
    parser = _HTMLTextParser()
    parser.feed(raw)
    text = parser.get_text()
    if not text:
        raise ExtractionError(f"No extractable text found in HTML '{filename}'")
    return text


def _extract_docx_bytes(data: bytes, filename: str) -> str:
    """Extract text from DOCX bytes (requires optional python-docx dependency)."""
    try:
        import docx  # type: ignore
    except ImportError as exc:
        raise UnsupportedFileError(
            "DOCX support requires the optional 'python-docx' package "
            "(install with: pip install 'doc-intelligence[docx]')"
        ) from exc

    try:
        document = docx.Document(io.BytesIO(data))
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
                if cells:
                    paragraphs.append(" | ".join(cells))
        text = "\n\n".join(paragraphs).strip()
    except Exception as exc:
        raise ExtractionError(f"Failed to extract text from DOCX '{filename}': {exc}") from exc

    if not text:
        raise ExtractionError(f"No extractable text found in DOCX '{filename}'")
    return text


class DocumentExtractor:
    """Registry-based text extractor supporting PDF, Markdown, TXT, HTML, and optional DOCX."""

    def __init__(self) -> None:
        self._extractors: Dict[str, Callable[[bytes, str], str]] = {}
        for ext in TEXT_EXTENSIONS:
            self._extractors[ext] = _decode_bytes
        for ext in HTML_EXTENSIONS:
            self._extractors[ext] = _extract_html_bytes
        for ext in PDF_EXTENSIONS:
            self._extractors[ext] = _extract_pdf_bytes
        for ext in DOCX_EXTENSIONS:
            self._extractors[ext] = _extract_docx_bytes

    def register(
        self, extension: str, extractor_fn: Callable[[bytes, str], str]
    ) -> None:
        """Register a custom extractor callable for a file extension (e.g. '.rst')."""
        ext = extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        self._extractors[ext] = extractor_fn

    def supports(self, filename: str) -> bool:
        """Return True if the file extension has a registered extractor."""
        return Path(filename).suffix.lower() in self._extractors

    def extract_bytes(self, data: bytes, filename: str) -> str:
        """Extract text from raw file bytes using filename extension."""
        ext = Path(filename).suffix.lower()
        extractor = self._extractors.get(ext)
        if extractor is None:
            raise UnsupportedFileError(
                f"Unsupported file extension '{ext or '(none)'}' for '{filename}'. "
                f"Supported: {sorted(self._extractors.keys())}"
            )
        text = extractor(data, filename)
        if not text or not text.strip():
            raise ExtractionError(f"No text content found in '{filename}'")
        return text

    def extract_file(self, file_path: Path) -> str:
        """Extract text from a file path on disk."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return self.extract_bytes(path.read_bytes(), path.name)
