"""Layout-, table-, page-, and vision-aware text extraction across document formats."""

from __future__ import annotations

import csv
import io
import json
import logging
import mimetypes
import re
import threading
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import pdfplumber
import pypdfium2 as pdfium
import yaml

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
IMAGE_EXTENSIONS: Set[str] = {".png", ".jpg", ".jpeg", ".webp"}

SUPPORTED_EXTENSIONS: Set[str] = (
    TEXT_EXTENSIONS | HTML_EXTENSIONS | PDF_EXTENSIONS | DOCX_EXTENSIONS | IMAGE_EXTENSIONS
)

_IMAGE_MIME_TYPES: Dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


@dataclass
class ExtractedBlock:
    """Single extracted structural unit with optional page and heading provenance."""

    text: str
    page_number: Optional[int] = None
    section_path: Optional[str] = None
    block_type: str = "text"  # text | table | code | heading | image
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedDocument:
    """Structured extraction output retaining both blocks and flattened text."""

    blocks: List[ExtractedBlock]
    full_text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    empty_pages: List[int] = field(default_factory=list)


def infer_content_type(filename: str) -> str:
    """Infer MIME content type from a filename."""
    ext = Path(filename).suffix.lower()
    if ext in (".md", ".markdown"):
        return "text/markdown"
    if ext in _IMAGE_MIME_TYPES:
        return _IMAGE_MIME_TYPES[ext]
    mime_type, _ = mimetypes.guess_type(filename)
    return mime_type or "application/octet-stream"


def _format_markdown_table(rows: List[List[Any]]) -> str:
    """Render a 2D table of cells into a clean GitHub-flavored Markdown table."""
    cleaned_rows: List[List[str]] = []
    max_cols = 0
    for row in rows:
        cells = [
            re.sub(r"\s+", " ", str(cell or "")).strip().replace("|", "\\|")
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)
            max_cols = max(max_cols, len(cells))
    if not cleaned_rows or max_cols == 0:
        return ""

    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    header = padded[0]
    sep = ["---"] * max_cols
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


class _HTMLStructureParser(HTMLParser):
    """Structure-aware HTML parser preserving headings, tables, and code blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._heading_stack: List[Tuple[int, str]] = []
        self._in_heading: Optional[int] = None
        self._heading_buf: List[str] = []
        self._in_pre = False
        self._pre_buf: List[str] = []
        self._table_depth = 0
        self._table_rows: List[List[str]] = []
        self._cur_row: List[str] = []
        self._in_cell = False
        self._cell_buf: List[str] = []
        self._text_buf: List[str] = []
        self.blocks: List[ExtractedBlock] = []

    def _current_section(self) -> Optional[str]:
        if not self._heading_stack:
            return None
        return " > ".join(title for _, title in self._heading_stack)

    def _flush_text(self) -> None:
        raw = "".join(self._text_buf)
        self._text_buf.clear()
        cleaned = re.sub(r"\n{3,}", "\n\n", raw).strip()
        if cleaned:
            self.blocks.append(
                ExtractedBlock(
                    text=cleaned,
                    section_path=self._current_section(),
                    block_type="text",
                )
            )

    def handle_starttag(self, tag: str, attrs) -> None:
        low = tag.lower()
        if low in ("script", "style", "noscript"):
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        if low in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._flush_text()
            self._in_heading = int(low[1])
            self._heading_buf.clear()
        elif low == "pre":
            self._flush_text()
            self._in_pre = True
            self._pre_buf.clear()
        elif low == "table":
            if self._table_depth == 0:
                self._flush_text()
                self._table_rows = []
            self._table_depth += 1
        elif self._table_depth > 0 and low == "tr":
            self._cur_row = []
        elif self._table_depth > 0 and low in ("td", "th"):
            self._in_cell = True
            self._cell_buf.clear()
        elif low in ("p", "div", "br", "li"):
            if self._in_cell:
                self._cell_buf.append(" ")
            elif self._table_depth == 0:
                self._text_buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in ("script", "style", "noscript"):
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return

        if low in ("h1", "h2", "h3", "h4", "h5", "h6") and self._in_heading is not None:
            level = self._in_heading
            title = re.sub(r"\s+", " ", "".join(self._heading_buf)).strip()
            self._in_heading = None
            self._heading_buf.clear()
            if title:
                while self._heading_stack and self._heading_stack[-1][0] >= level:
                    self._heading_stack.pop()
                self._heading_stack.append((level, title))
                self.blocks.append(
                    ExtractedBlock(
                        text=f"{'#' * level} {title}",
                        section_path=self._current_section(),
                        block_type="heading",
                    )
                )
        elif low == "pre" and self._in_pre:
            code_text = "".join(self._pre_buf).strip("\n")
            self._in_pre = False
            self._pre_buf.clear()
            if code_text.strip():
                self.blocks.append(
                    ExtractedBlock(
                        text=f"```\n{code_text}\n```",
                        section_path=self._current_section(),
                        block_type="code",
                    )
                )
        elif self._table_depth > 0 and low in ("td", "th") and self._in_cell:
            self._cur_row.append(re.sub(r"\s+", " ", "".join(self._cell_buf)).strip())
            self._in_cell = False
            self._cell_buf.clear()
        elif self._table_depth > 0 and low == "tr":
            if self._cur_row:
                self._table_rows.append(self._cur_row)
            self._cur_row = []
        elif low == "table" and self._table_depth > 0:
            self._table_depth -= 1
            if self._table_depth == 0:
                if self._in_cell:
                    self._cur_row.append(
                        re.sub(r"\s+", " ", "".join(self._cell_buf)).strip()
                    )
                    self._in_cell = False
                    self._cell_buf.clear()
                if self._cur_row:
                    self._table_rows.append(self._cur_row)
                    self._cur_row = []
                md_table = _format_markdown_table(self._table_rows)
                self._table_rows = []
                if md_table:
                    self.blocks.append(
                        ExtractedBlock(
                            text=md_table,
                            section_path=self._current_section(),
                            block_type="table",
                        )
                    )
        elif low in ("p", "div", "li"):
            if self._in_cell:
                self._cell_buf.append(" ")
            elif self._table_depth == 0:
                self._text_buf.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_heading is not None:
            self._heading_buf.append(data)
        elif self._in_pre:
            self._pre_buf.append(data)
        elif self._in_cell:
            self._cell_buf.append(data)
        else:
            self._text_buf.append(data)

    def finalize(self) -> List[ExtractedBlock]:
        if self._in_heading is not None:
            self.handle_endtag(f"h{self._in_heading}")
        if self._in_pre:
            self.handle_endtag("pre")
        while self._table_depth > 0:
            self.handle_endtag("table")
        self._flush_text()
        return self.blocks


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


def _parse_markdown_blocks(text: str) -> List[ExtractedBlock]:
    """Parse Markdown text into heading, code, table, and prose blocks with section breadcrumbs."""
    lines = text.splitlines()
    blocks: List[ExtractedBlock] = []
    heading_stack: List[Tuple[int, str]] = []
    buf: List[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_lines: List[str] = []

    def _section() -> Optional[str]:
        return " > ".join(t for _, t in heading_stack) if heading_stack else None

    def _flush_buf() -> None:
        joined = "\n".join(buf).strip()
        buf.clear()
        if joined:
            blocks.append(
                ExtractedBlock(
                    text=joined,
                    section_path=_section(),
                    block_type="text",
                )
            )

    for line in lines:
        stripped = line.strip()
        if in_fence:
            fence_lines.append(line)
            if re.match(
                rf"^{re.escape(fence_char)}{{{fence_len},}}\s*$", stripped
            ):
                in_fence = False
                blocks.append(
                    ExtractedBlock(
                        text="\n".join(fence_lines),
                        section_path=_section(),
                        block_type="code",
                    )
                )
                fence_lines.clear()
            continue

        fence_open = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_open:
            _flush_buf()
            in_fence = True
            fence_token = fence_open.group(1)
            fence_char = fence_token[0]
            fence_len = len(fence_token)
            fence_lines = [line]
            continue

        m = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if m:
            _flush_buf()
            level = len(m.group(1))
            title = m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            blocks.append(
                ExtractedBlock(
                    text=line.strip(),
                    section_path=_section(),
                    block_type="heading",
                )
            )
            continue

        if not stripped:
            _flush_buf()
        else:
            buf.append(line)

    if in_fence and fence_lines:
        blocks.append(
            ExtractedBlock(
                text="\n".join(fence_lines),
                section_path=_section(),
                block_type="code",
            )
        )
    _flush_buf()
    return blocks


def _extract_csv_document(data: bytes, filename: str) -> ExtractedDocument:
    text = _decode_bytes(data, filename)
    try:
        reader = csv.reader(io.StringIO(text))
        rows = [row for row in reader if any(c.strip() for c in row)]
    except csv.Error as exc:
        raise ExtractionError(f"Invalid CSV in '{filename}': {exc}") from exc
    if not rows:
        raise ExtractionError(f"No rows found in CSV '{filename}'")

    header = rows[0]
    data_rows = rows[1:]
    if not data_rows:
        md = _format_markdown_table([header])
        return ExtractedDocument(
            blocks=[ExtractedBlock(text=md, block_type="table", metadata={"columns": header})],
            full_text=md,
            metadata={"columns": header, "row_count": 0},
        )

    batch_size = 20
    blocks: List[ExtractedBlock] = []
    for start in range(0, len(data_rows), batch_size):
        chunk_rows = [header] + data_rows[start : start + batch_size]
        md = _format_markdown_table(chunk_rows)
        if md:
            blocks.append(
                ExtractedBlock(
                    text=md,
                    section_path=f"Rows {start + 1}-{start + len(chunk_rows) - 1}",
                    block_type="table",
                    metadata={"columns": header},
                )
            )
    full_text = "\n\n".join(b.text for b in blocks)
    return ExtractedDocument(
        blocks=blocks,
        full_text=full_text,
        metadata={"columns": header, "row_count": len(data_rows)},
    )


def _extract_structured_config_document(
    data: bytes, filename: str, ext: str
) -> ExtractedDocument:
    text = _decode_bytes(data, filename)
    try:
        parsed = json.loads(text) if ext == ".json" else yaml.safe_load(text)
    except Exception:
        return ExtractedDocument(
            blocks=[ExtractedBlock(text=text.strip(), block_type="code")],
            full_text=text.strip(),
        )

    blocks: List[ExtractedBlock] = []
    if isinstance(parsed, dict):
        for key, val in parsed.items():
            serialized = (
                json.dumps({key: val}, indent=2, ensure_ascii=False)
                if ext == ".json"
                else yaml.safe_dump({key: val}, sort_keys=False, allow_unicode=True).strip()
            )
            blocks.append(
                ExtractedBlock(
                    text=serialized,
                    section_path=str(key),
                    block_type="code",
                )
            )
    elif isinstance(parsed, list):
        for idx, item in enumerate(parsed):
            serialized = (
                json.dumps(item, indent=2, ensure_ascii=False)
                if ext == ".json"
                else yaml.safe_dump(item, sort_keys=False, allow_unicode=True).strip()
            )
            blocks.append(
                ExtractedBlock(
                    text=serialized,
                    section_path=f"item[{idx}]",
                    block_type="code",
                )
            )
    else:
        blocks.append(ExtractedBlock(text=text.strip(), block_type="code"))

    if not blocks:
        blocks.append(ExtractedBlock(text=text.strip(), block_type="code"))
    return ExtractedDocument(
        blocks=blocks,
        full_text="\n\n".join(b.text for b in blocks) or text.strip(),
    )


def _point_in_bboxes(
    x0: float, top: float, bboxes: List[Tuple[float, float, float, float]]
) -> bool:
    for bx0, btop, bx1, bbot in bboxes:
        if bx0 <= x0 <= bx1 and btop <= top <= bbot:
            return True
    return False


def _extract_pdf_document(data: bytes, filename: str) -> ExtractedDocument:
    """Extract per-page text and Markdown tables from PDF bytes with pdfplumber and pypdfium2 fallback."""
    blocks: List[ExtractedBlock] = []
    empty_pages: List[int] = []
    page_count = 0

    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            page_count = len(pdf.pages)
            for page_num, page in enumerate(pdf.pages, 1):
                page_has_content = False
                try:
                    table_bboxes: List[Tuple[float, float, float, float]] = []
                    table_blocks: List[ExtractedBlock] = []
                    try:
                        found_tables = page.find_tables() or []
                        for tbl in found_tables:
                            rows = tbl.extract()
                            md_table = _format_markdown_table(rows or [])
                            if md_table:
                                table_bboxes.append(tbl.bbox)
                                table_blocks.append(
                                    ExtractedBlock(
                                        text=md_table,
                                        page_number=page_num,
                                        block_type="table",
                                    )
                                )
                    except Exception:
                        table_bboxes = []
                        table_blocks = []

                    if table_bboxes:
                        filtered = page.filter(
                            lambda obj, boxes=table_bboxes: not _point_in_bboxes(
                                float(obj.get("x0", 0.0)),
                                float(obj.get("top", 0.0)),
                                boxes,
                            )
                        )
                        try:
                            page_text = filtered.extract_text()
                        finally:
                            if hasattr(filtered, "flush_cache"):
                                filtered.flush_cache()
                            if hasattr(filtered, "close"):
                                filtered.close()
                    else:
                        page_text = page.extract_text()

                    if page_text and page_text.strip():
                        blocks.append(
                            ExtractedBlock(
                                text=page_text.strip(),
                                page_number=page_num,
                                block_type="text",
                            )
                        )
                        page_has_content = True

                    for tb in table_blocks:
                        blocks.append(tb)
                        page_has_content = True
                except Exception as exc:
                    logger.warning(
                        "pdfplumber failed on page %d of %s: %s",
                        page_num,
                        filename,
                        exc,
                    )
                finally:
                    if hasattr(page, "flush_cache"):
                        page.flush_cache()
                    if hasattr(page, "close"):
                        page.close()
                if not page_has_content:
                    empty_pages.append(page_num)
    except Exception as exc:
        logger.warning("pdfplumber failed for %s (%s), trying pypdfium2", filename, exc)
        blocks.clear()
        empty_pages.clear()

    if not blocks:
        try:
            pdf_doc = pdfium.PdfDocument(data)
            try:
                page_count = len(pdf_doc)
                for page_num, page in enumerate(pdf_doc, 1):
                    page_has_content = False
                    try:
                        textpage = page.get_textpage()
                        try:
                            page_text = textpage.get_text_bounded()
                        finally:
                            textpage.close()
                        if page_text and page_text.strip():
                            blocks.append(
                                ExtractedBlock(
                                    text=page_text.strip(),
                                    page_number=page_num,
                                    block_type="text",
                                )
                            )
                            page_has_content = True
                    except Exception as exc:
                        logger.warning(
                            "pypdfium2 failed on page %d of %s: %s",
                            page_num,
                            filename,
                            exc,
                        )
                    finally:
                        page.close()
                    if not page_has_content:
                        empty_pages.append(page_num)
            finally:
                pdf_doc.close()
        except Exception as exc:
            raise ExtractionError(
                f"Failed to extract text from PDF '{filename}': {exc}"
            ) from exc

    full_text = "\n\n".join(b.text for b in blocks if b.text.strip())
    return ExtractedDocument(
        blocks=blocks,
        full_text=full_text,
        metadata={"page_count": page_count},
        empty_pages=empty_pages,
    )


def _extract_html_document(data: bytes, filename: str) -> ExtractedDocument:
    raw = _decode_bytes(data, filename)
    parser = _HTMLStructureParser()
    parser.feed(raw)
    parser.close()
    blocks = parser.finalize()
    full_text = "\n\n".join(b.text for b in blocks if b.text.strip())
    if not full_text:
        raise ExtractionError(f"No extractable text found in HTML '{filename}'")
    return ExtractedDocument(blocks=blocks, full_text=full_text)


def _extract_docx_document(data: bytes, filename: str) -> ExtractedDocument:
    try:
        import docx  # type: ignore
    except ImportError as exc:
        raise UnsupportedFileError(
            "DOCX support requires the optional 'python-docx' package "
            "(install with: pip install 'doc-intelligence[docx]')"
        ) from exc

    try:
        document = docx.Document(io.BytesIO(data))
        blocks: List[ExtractedBlock] = []
        heading_stack: List[Tuple[int, str]] = []

        # Iterate body elements in natural document order (paragraphs & tables interleaved)
        para_by_el = {p._element: p for p in document.paragraphs}
        table_by_el = {t._element: t for t in document.tables}

        for child in document.element.body:
            if child in para_by_el:
                para = para_by_el[child]
                text = (para.text or "").strip()
                if not text:
                    continue
                style_name = (
                    para.style.name if getattr(para, "style", None) else ""
                ) or ""
                m = re.match(r"Heading\s*(\d+)", style_name, re.IGNORECASE)
                if m:
                    level = int(m.group(1))
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, text))
                    blocks.append(
                        ExtractedBlock(
                            text=f"{'#' * min(level, 6)} {text}",
                            section_path=" > ".join(t for _, t in heading_stack),
                            block_type="heading",
                        )
                    )
                else:
                    blocks.append(
                        ExtractedBlock(
                            text=text,
                            section_path=(
                                " > ".join(t for _, t in heading_stack)
                                if heading_stack
                                else None
                            ),
                            block_type="text",
                        )
                    )
            elif child in table_by_el:
                tbl = table_by_el[child]
                rows = [
                    [cell.text.strip() for cell in row.cells] for row in tbl.rows
                ]
                md = _format_markdown_table(rows)
                if md:
                    blocks.append(
                        ExtractedBlock(
                            text=md,
                            section_path=(
                                " > ".join(t for _, t in heading_stack)
                                if heading_stack
                                else None
                            ),
                            block_type="table",
                        )
                    )

        full_text = "\n\n".join(b.text for b in blocks if b.text.strip())
    except Exception as exc:
        raise ExtractionError(
            f"Failed to extract text from DOCX '{filename}': {exc}"
        ) from exc

    if not full_text:
        raise ExtractionError(f"No extractable text found in DOCX '{filename}'")
    return ExtractedDocument(blocks=blocks, full_text=full_text)


_RAPID_OCR_LOCK = threading.Lock()
_RAPID_OCR_ENGINE: Optional[Any] = None


def _get_rapid_ocr() -> Any:
    global _RAPID_OCR_ENGINE
    if _RAPID_OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        _RAPID_OCR_ENGINE = RapidOCR()
    return _RAPID_OCR_ENGINE


def _render_pdf_page_png(data: bytes, page_num: int, scale: float = 2.0) -> Optional[bytes]:
    """Render a single 1-indexed PDF page to PNG bytes via pypdfium2 and release resources."""
    pdf_doc = pdfium.PdfDocument(data)
    try:
        if not (1 <= page_num <= len(pdf_doc)):
            return None
        page = pdf_doc[page_num - 1]
        bitmap = None
        pil_img = None
        buf = io.BytesIO()
        try:
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil()
            pil_img.save(buf, format="PNG")
            return buf.getvalue()
        finally:
            buf.close()
            if pil_img is not None:
                pil_img.close()
            if bitmap is not None and hasattr(bitmap, "close"):
                bitmap.close()
            page.close()
    finally:
        pdf_doc.close()


def _render_pdf_pages_png(
    data: bytes, page_numbers: List[int], scale: float = 2.0
) -> List[Tuple[int, bytes]]:
    """Render selected 1-indexed PDF pages to PNG bytes via pypdfium2."""
    rendered: List[Tuple[int, bytes]] = []
    for page_num in page_numbers:
        png = _render_pdf_page_png(data, page_num, scale=scale)
        if png is not None:
            rendered.append((page_num, png))
    return rendered


def _ocr_image_bytes(image_bytes: bytes) -> str:
    """Run optional local OCR (rapidocr_onnxruntime or pytesseract) on image bytes."""
    try:
        with _RAPID_OCR_LOCK:
            engine = _get_rapid_ocr()
            result, _ = engine(image_bytes)
        if result:
            return "\n".join(str(item[1]) for item in result if len(item) > 1).strip()
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("RapidOCR failed: %s", exc)

    try:
        import pytesseract  # type: ignore
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(image_bytes)) as img:
            return pytesseract.image_to_string(img).strip()
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("pytesseract failed: %s", exc)

    return ""


class DocumentExtractor:
    """Registry-based extractor preserving layout, pages, tables, and optional OCR/Vision."""

    def __init__(self) -> None:
        self._extractors: Dict[str, Callable[[bytes, str], str]] = {}
        self._structured_extractors: Dict[
            str, Callable[[bytes, str], ExtractedDocument]
        ] = {}

        for ext in TEXT_EXTENSIONS:
            self._extractors[ext] = _decode_bytes
        for ext in HTML_EXTENSIONS:
            self._extractors[ext] = lambda d, f: _extract_html_document(d, f).full_text
            self._structured_extractors[ext] = _extract_html_document
        for ext in PDF_EXTENSIONS:
            self._extractors[ext] = lambda d, f: self._require_pdf_text(
                _extract_pdf_document(d, f), f
            )
            self._structured_extractors[ext] = _extract_pdf_document
        for ext in DOCX_EXTENSIONS:
            self._extractors[ext] = lambda d, f: _extract_docx_document(d, f).full_text
            self._structured_extractors[ext] = _extract_docx_document
        for ext in IMAGE_EXTENSIONS:
            self._extractors[ext] = self._extract_image_sync
            self._structured_extractors[ext] = self._extract_image_doc_sync

    @staticmethod
    def _require_pdf_text(doc: ExtractedDocument, filename: str) -> str:
        if not doc.full_text.strip():
            raise ExtractionError(f"No extractable text found in PDF '{filename}'")
        return doc.full_text

    @staticmethod
    def _extract_image_doc_sync(data: bytes, filename: str) -> ExtractedDocument:
        ocr_text = _ocr_image_bytes(data)
        blocks = (
            [ExtractedBlock(text=ocr_text, page_number=1, block_type="image")]
            if ocr_text
            else []
        )
        return ExtractedDocument(
            blocks=blocks,
            full_text=ocr_text,
            metadata={"is_image": True},
            empty_pages=[] if ocr_text else [1],
        )

    @classmethod
    def _extract_image_sync(cls, data: bytes, filename: str) -> str:
        doc = cls._extract_image_doc_sync(data, filename)
        if not doc.full_text.strip():
            raise ExtractionError(
                f"No text extracted from image '{filename}'. "
                "Enable vision_extraction=True or install an OCR backend (rapidocr-onnxruntime / pytesseract)."
            )
        return doc.full_text

    def register(
        self, extension: str, extractor_fn: Callable[[bytes, str], str]
    ) -> None:
        """Register a custom extractor callable for a file extension (e.g. '.xml')."""
        ext = extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        self._extractors[ext] = extractor_fn
        self._structured_extractors.pop(ext, None)

    def supports(self, filename: str) -> bool:
        """Return True if the file extension has a registered extractor."""
        return Path(filename).suffix.lower() in self._extractors

    def extract_document_bytes(self, data: bytes, filename: str) -> ExtractedDocument:
        """Extract structured blocks and provenance synchronously from bytes."""
        ext = Path(filename).suffix.lower()
        if ext not in self._extractors:
            raise UnsupportedFileError(
                f"Unsupported file extension '{ext or '(none)'}' for '{filename}'. "
                f"Supported: {sorted(self._extractors.keys())}"
            )

        if ext in self._structured_extractors:
            return self._structured_extractors[ext](data, filename)

        if ext == ".csv":
            return _extract_csv_document(data, filename)
        if ext in (".json", ".yaml", ".yml"):
            return _extract_structured_config_document(data, filename, ext)

        raw_text = self._extractors[ext](data, filename)
        if ext in (".md", ".markdown"):
            blocks = _parse_markdown_blocks(raw_text)
            return ExtractedDocument(blocks=blocks, full_text=raw_text.strip())

        return ExtractedDocument(
            blocks=[ExtractedBlock(text=raw_text.strip(), block_type="text")],
            full_text=raw_text.strip(),
        )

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

    async def extract_document_async(
        self,
        data: bytes,
        filename: str,
        *,
        ocr_strategy: str = "none",
        vision_extraction: bool = False,
        vision_provider: Optional[Any] = None,
        vision_model: Optional[str] = None,
    ) -> ExtractedDocument:
        """
        Extract structured blocks, optionally enriching empty/scanned PDF pages or images
        via OCR or multimodal Vision LLM providers.
        """
        import asyncio

        ext = Path(filename).suffix.lower()
        need_ocr = ocr_strategy in ("auto", "always")
        need_vision = bool(
            vision_extraction
            and vision_provider is not None
            and getattr(vision_provider, "supports_vision", False)
            and vision_model
        )

        if ext in IMAGE_EXTENSIONS:
            if ext not in self._extractors:
                raise UnsupportedFileError(f"Unsupported image extension '{ext}'")
            doc = ExtractedDocument(
                blocks=[],
                full_text="",
                metadata={"is_image": True},
                empty_pages=[1],
            )
            mime = _IMAGE_MIME_TYPES.get(ext, "image/png")
            if need_ocr:
                ocr_txt = await asyncio.to_thread(_ocr_image_bytes, data)
                if ocr_txt:
                    doc.blocks.append(
                        ExtractedBlock(text=ocr_txt, page_number=1, block_type="image")
                    )
            if not doc.blocks and need_vision:
                vis_txt, _ = await vision_provider.describe_images(
                    model=vision_model,
                    prompt=(
                        "Extract all visible text, tables (as Markdown), labels, and key details "
                        "from this image accurately without fabricating missing data."
                    ),
                    images=[(data, mime)],
                )
                if vis_txt and vis_txt.strip():
                    doc.blocks.append(
                        ExtractedBlock(
                            text=vis_txt.strip(), page_number=1, block_type="image"
                        )
                    )
        else:
            doc = await asyncio.to_thread(self.extract_document_bytes, data, filename)

        if ext == ".pdf":
            if ocr_strategy == "always":
                total_pages = int(doc.metadata.get("page_count") or 0)
                target_pages = list(range(1, total_pages + 1))
            elif ocr_strategy == "auto" or need_vision:
                target_pages = list(doc.empty_pages)
            else:
                target_pages = []

            if target_pages and (need_ocr or need_vision):
                if ocr_strategy == "always":
                    target_set = set(target_pages)
                    doc.blocks = [b for b in doc.blocks if b.page_number not in target_set]

                for page_num in target_pages:
                    png_bytes = await asyncio.to_thread(
                        _render_pdf_page_png, data, page_num
                    )
                    if not png_bytes:
                        continue
                    extracted_page_text = ""
                    if need_ocr:
                        extracted_page_text = await asyncio.to_thread(
                            _ocr_image_bytes, png_bytes
                        )
                    if not extracted_page_text and need_vision:
                        vis_txt, _ = await vision_provider.describe_images(
                            model=vision_model,
                            prompt=(
                                f"Transcribe all text and Markdown tables on page {page_num} of '{filename}'. "
                                "Be exact and preserve numbers, headings, and lists."
                            ),
                            images=[(png_bytes, "image/png")],
                        )
                        extracted_page_text = vis_txt.strip()

                    if extracted_page_text:
                        doc.blocks.append(
                            ExtractedBlock(
                                text=extracted_page_text,
                                page_number=page_num,
                                block_type="image",
                            )
                        )

        doc.blocks.sort(key=lambda b: (b.page_number or 0))
        doc.full_text = "\n\n".join(b.text for b in doc.blocks if b.text.strip()).strip()
        if not doc.full_text:
            raise ExtractionError(f"No extractable text found in '{filename}'")
        return doc
