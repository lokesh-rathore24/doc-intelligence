"""Document extraction, chunking, ingestion lifecycle, and structured output tests."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import docx
import pytest
from pydantic import BaseModel

from doc_intelligence import (
    AsyncDocIntelligence,
    DocIntelligenceConfig,
    UnsupportedFileError,
)
from doc_intelligence.ingestion.chunking import Chunker
from doc_intelligence.ingestion.extractors import DocumentExtractor
from tests.fakes import FakeAsyncOpenAI


@pytest.mark.asyncio
async def test_recursive_and_llm_chunking():
    fake_openai = FakeAsyncOpenAI()
    chunker = Chunker(
        chunk_size=80,
        chunk_overlap=15,
        min_chunk_size=10,
        strategy="recursive",
    )
    text = (
        "# Overview\n\nFirst paragraph explains authentication.\n\n"
        "Second paragraph explains order sync in detail.\n\n"
        "Third paragraph covers webhooks and retries."
    )
    chunks = await chunker.chunk_document(text, metadata={"source_file": "guide.md"})
    assert len(chunks) >= 2
    assert all(c["metadata"]["is_markdown"] is True for c in chunks)
    assert all(c["metadata"]["chunking_method"] == "recursive" for c in chunks)

    llm_chunker = Chunker(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_size=10,
        strategy="llm",
        openai_client=fake_openai,
    )
    llm_chunks = await llm_chunker.chunk_document(text)
    assert [c["text"] for c in llm_chunks] == ["Chunk A content", "Chunk B content"]


@pytest.mark.asyncio
async def test_extractors_html_docx_and_pdf():
    extractor = DocumentExtractor()

    html_bytes = (
        b"<html><head><style>body{}</style><script>alert(1)</script></head>"
        b"<body><h1>Title</h1><p>Hello world from HTML.</p></body></html>"
    )
    html_text = extractor.extract_bytes(html_bytes, "page.html")
    assert "Title" in html_text
    assert "Hello world from HTML." in html_text
    assert "alert(1)" not in html_text

    doc = docx.Document()
    doc.add_paragraph("Contract Section 1: Confidentiality")
    buf = io.BytesIO()
    doc.save(buf)
    docx_text = extractor.extract_bytes(buf.getvalue(), "contract.docx")
    assert "Contract Section 1: Confidentiality" in docx_text

    minimal_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 44 >> stream\nBT /F1 12 Tf 10 100 Td (Hello PDF World) Tj ET\nendstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
        b"0000000115 00000 n \n0000000241 00000 n \n0000000335 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n405\n%%EOF\n"
    )
    pdf_text = extractor.extract_bytes(minimal_pdf, "sample.pdf")
    assert "Hello PDF World" in pdf_text


@pytest.mark.asyncio
async def test_unsupported_file_rejected(sdk_client):
    client, _ = sdk_client
    kb = await client.create_knowledge_base("Strict KB")
    with pytest.raises(UnsupportedFileError):
        await client.upload_document(kb.id, b"binarydata", filename="archive.exe")


@pytest.mark.asyncio
async def test_ingest_sample_data_directory(sdk_client):
    client, _ = sdk_client
    sample_dir = Path("./sample_data")
    if not sample_dir.exists():
        pytest.skip("sample_data directory not present")

    kb = await client.create_knowledge_base("Sample Multi-Format Docs")
    docs = await client.ingest_directory(kb.id, sample_dir)
    assert len(docs) == 13
    assert all(d.status == "ready" and d.chunk_count > 0 for d in docs)

    res = await client.search(kb.id, "Northstar Cloud Enterprise SLA uptime", limit=3)
    assert res.total_found >= 1

    pdf_res = await client.search(kb.id, "Vertex Labs home office allowance", limit=3)
    assert pdf_res.total_found >= 1


@pytest.mark.asyncio
async def test_schedule_document_upload_avoids_retaining_bytes_on_disk_storage(
    tmp_path: Path,
):
    fake_openai = FakeAsyncOpenAI()
    disk_cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'disk_bg.db'}",
        storage_dir=str(tmp_path / "disk_uploads"),
        openai_api_key="test-key",
    )
    async with AsyncDocIntelligence(disk_cfg, openai_client=fake_openai) as client:
        kb = await client.create_knowledge_base("Disk BG KB")
        info, buffered, should_proc = await client.schedule_document_upload(
            kb.id, b"Disk-backed background ingestion content.", filename="bg.txt"
        )
        assert should_proc is True
        assert buffered is None
        done_info = await client.process_pending_document(kb.id, info.id, buffered)
        assert done_info.status == "ready"
        assert done_info.chunk_count >= 1

    mem_cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'mem_bg.db'}",
        storage_dir=None,
        openai_api_key="test-key",
    )
    async with AsyncDocIntelligence(mem_cfg, openai_client=fake_openai) as client:
        kb = await client.create_knowledge_base("Mem BG KB")
        info, buffered, should_proc = await client.schedule_document_upload(
            kb.id, b"Memory-only background ingestion content.", filename="mem.txt"
        )
        assert should_proc is True
        assert isinstance(buffered, bytes)
        done_info = await client.process_pending_document(kb.id, info.id, buffered)
        assert done_info.status == "ready"
        assert done_info.chunk_count >= 1


@pytest.mark.asyncio
async def test_structured_extraction_csv_html_markdown_and_pdf_provenance(
    tmp_path: Path,
):
    from PIL import Image

    extractor = DocumentExtractor()

    html_bytes = (
        b"<html><body><h1>Billing Policy</h1><p>Net 30 terms apply.</p>"
        b"<table><tr><th>Plan</th><th>Price</th></tr><tr><td>Pro</td><td>$49</td></tr></table>"
        b"</body></html>"
    )
    html_doc = extractor.extract_document_bytes(html_bytes, "billing.html")
    assert any(
        b.block_type == "table" and "| Pro | $49 |" in b.text for b in html_doc.blocks
    )
    assert any(b.section_path == "Billing Policy" for b in html_doc.blocks)

    csv_rows = ["sku,price"] + [f"ITEM-{i},{i * 10}" for i in range(1, 26)]
    csv_doc = extractor.extract_document_bytes(
        "\n".join(csv_rows).encode("utf-8"), "catalog.csv"
    )
    assert len(csv_doc.blocks) == 2
    assert all("| sku | price |" in b.text for b in csv_doc.blocks)

    pdf_2pages = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length 48 >> stream\nBT /F1 12 Tf 10 100 Td (Alpha Page One Clause) Tj ET\nendstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"6 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
        b"/Contents 7 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"7 0 obj << /Length 48 >> stream\nBT /F1 12 Tf 10 100 Td (Beta Page Two Clause) Tj ET\nendstream endobj\n"
        b"xref\n0 8\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
        b"0000000121 00000 n \n0000000247 00000 n \n0000000345 00000 n \n"
        b"0000000415 00000 n \n0000000541 00000 n \n"
        b"trailer << /Size 8 /Root 1 0 R >>\nstartxref\n639\n%%EOF\n"
    )

    class InvoiceSummary(BaseModel):
        vendor: str
        total_usd: float
        line_items: list[str]

    class StructuredFakeOpenAI(FakeAsyncOpenAI):
        def __init__(self) -> None:
            super().__init__()
            base_chat = self.chat.completions

            class _StructuredChat:
                async def create(self, **kwargs):
                    msgs = kwargs.get("messages") or []
                    last = msgs[-1]["content"] if msgs else ""
                    if isinstance(last, str) and "Target JSON Schema:" in last:
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content='{"vendor": "Acme Corp", "total_usd": 499.0, "line_items": ["Cloud Plan"]}'
                                    )
                                )
                            ],
                            usage=SimpleNamespace(
                                prompt_tokens=10, completion_tokens=5, total_tokens=15
                            ),
                        )
                    if isinstance(last, str) and "key_topics" in last:
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content='{"summary": "Two-page policy.", "document_type": "policy", "language": "en", "key_topics": ["alpha", "beta"]}'
                                    )
                                )
                            ],
                            usage=SimpleNamespace(
                                prompt_tokens=10, completion_tokens=5, total_tokens=15
                            ),
                        )
                    if isinstance(last, list):
                        return SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content="Vision extracted receipt total $49"
                                    )
                                )
                            ],
                            usage=SimpleNamespace(
                                prompt_tokens=10, completion_tokens=5, total_tokens=15
                            ),
                        )
                    return await base_chat.create(**kwargs)

            self.chat = SimpleNamespace(completions=_StructuredChat())

    fake_oai = StructuredFakeOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'phase3.db'}",
        storage_dir=None,
        openai_api_key="ok",
        default_chunk_size=30,
        default_chunk_overlap=5,
        default_min_chunk_size=5,
    )
    async with AsyncDocIntelligence(cfg, openai_client=fake_oai) as client:
        kb = await client.create_knowledge_base("Phase3 KB")
        pdf_doc = await client.upload_document(
            kb.id, pdf_2pages, filename="twopage.pdf"
        )
        assert pdf_doc.metadata.get("page_count") == 2

        reply = await client.chat(kb.id, "Beta Page Two Clause", min_score=0.0)
        assert any(s.page_number in (1, 2) for s in reply.sources)

        extracted = await client.extract_structured(
            b"Invoice from Acme Corp for Cloud Plan totaling $499.00",
            InvoiceSummary,
            filename="invoice.txt",
        )
        assert extracted.vendor == "Acme Corp"
        assert extracted.total_usd == 499.0

        summary = await client.summarize_document(pdf_doc.id, kb_id=kb.id)
        assert summary.document_type == "policy"
        assert "alpha" in summary.key_topics

        img_buf = io.BytesIO()
        Image.new("RGB", (20, 20), color="white").save(img_buf, format="PNG")
        img_doc = await client.upload_document(
            kb.id, img_buf.getvalue(), filename="receipt.png", vision_extraction=True
        )
        assert img_doc.status == "ready"
        img_hits = await client.search(
            kb.id, "receipt total", filters={"document_id": img_doc.id}, min_score=0.0
        )
        img_hits_sorted = sorted(
            img_hits.results, key=lambda r: r.metadata.get("chunk_index", 0)
        )
        combined_img = " ".join(r.text for r in img_hits_sorted)
        assert "Vision extracted receipt" in combined_img
        assert "$49" in combined_img


@pytest.mark.asyncio
async def test_reprocess_reindex_concurrent_ingest_and_pagination(tmp_path: Path):
    fake_oai = FakeAsyncOpenAI()
    cfg = DocIntelligenceConfig(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'phase5_life.db'}",
        storage_dir=str(tmp_path / "uploads"),
        openai_api_key="ok",
        default_chunk_size=120,
        default_chunk_overlap=20,
        default_min_chunk_size=10,
    )
    doc_dir = tmp_path / "batch_docs"
    doc_dir.mkdir()
    (doc_dir / "a.txt").write_text("First document body. " * 10, encoding="utf-8")
    (doc_dir / "b.txt").write_text("Second document body. " * 10, encoding="utf-8")
    (doc_dir / "bad.html").write_text("<html><script>x</script></html>", encoding="utf-8")

    async with AsyncDocIntelligence(cfg, openai_client=fake_oai) as client:
        kb1 = await client.create_knowledge_base("KB-1")
        kb2 = await client.create_knowledge_base("KB-2")
        await client.create_knowledge_base("KB-3")

        page1 = await client.list_knowledge_bases(limit=2, offset=0)
        page2 = await client.list_knowledge_bases(limit=2, offset=2)
        assert len(page1) == 2
        assert len(page2) == 1

        ingested = await client.ingest_directory(
            kb1.id, doc_dir, max_concurrency=3, on_error="skip"
        )
        assert len(ingested) == 2
        assert all(d.status == "ready" for d in ingested)

        old_chunks = sum(d.chunk_count for d in ingested)
        await client.update_knowledge_base(
            kb1.id, chunk_size=50, chunk_overlap=0, min_chunk_size=10
        )
        reindexed = await client.reindex_knowledge_base(kb1.id)
        new_chunks = sum(d.chunk_count for d in reindexed)
        assert new_chunks > old_chunks

        ready_page = await client.list_documents(
            kb1.id, status="ready", limit=1, offset=0
        )
        assert len(ready_page) == 1
        assert await client.list_documents(kb1.id, status="failed") != []

        failed_docs = await client.list_documents(kb1.id, status="failed")
        Path(failed_docs[0].file_path).write_text(
            "<html><p>Recovered page content</p></html>", encoding="utf-8"
        )
        retried_one = await client.retry_document(failed_docs[0].id, kb_id=kb1.id)
        assert retried_one.status == "ready"

        from doc_intelligence import ValidationError

        with pytest.raises(ValidationError):
            await client.retry_document(retried_one.id, kb_id=kb1.id)

        # Bulk retry continues cleanly even if one failed file stays broken
        (doc_dir / "bad2.html").write_text("<html><script>z</script></html>", encoding="utf-8")
        (doc_dir / "bad3.html").write_text("<html><script>y</script></html>", encoding="utf-8")
        await client.ingest_directory(kb1.id, doc_dir, max_concurrency=3, on_error="skip")
        still_failed = await client.list_documents(kb1.id, status="failed")
        assert len(still_failed) == 2
        Path(still_failed[0].file_path).write_text(
            "<html><p>Recovered second doc</p></html>", encoding="utf-8"
        )
        retried = await client.retry_failed_documents(kb1.id)
        assert len(retried) == 1
        assert retried[0].status == "ready"
        assert len(await client.list_documents(kb1.id, status="failed")) == 1

        await client.create_agent("Ag1", system_prompt="p1", knowledge_base_id=kb1.id)
        await client.create_agent("Ag2", system_prompt="p2", knowledge_base_id=kb2.id)
        assert len(await client.list_agents(limit=1, offset=1)) == 1


@pytest.mark.asyncio
async def test_rapidocr_offline_extraction_and_sync_retry_facade(tmp_path: Path):
    pytest.importorskip("rapidocr_onnxruntime")
    from PIL import Image, ImageDraw, ImageFont

    from doc_intelligence import DocIntelligence, ExtractionError, ValidationError

    # Render clear text onto an in-memory PNG
    img = Image.new("RGB", (480, 120), color="white")
    draw = ImageDraw.Draw(img)
    draw.text(
        (20, 40), "INVOICE 9842 TOTAL 499 USD", fill="black", font=ImageFont.load_default()
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    extractor = DocumentExtractor()
    doc = await extractor.extract_document_async(
        png_bytes, "invoice.png", ocr_strategy="auto"
    )
    assert "9842" in doc.full_text
    assert "499" in doc.full_text

    # ocr_strategy="never" without vision raises ExtractionError
    with pytest.raises(ExtractionError):
        await extractor.extract_document_async(
            png_bytes, "invoice.png", ocr_strategy="never"
        )

    # Verify sync DocIntelligence retry_document / retry_failed_documents wrappers
    with DocIntelligence(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'sync_retry.db'}",
        storage_dir=str(tmp_path / "sync_uploads"),
        openai_api_key="test-key",
        openai_client=FakeAsyncOpenAI(),
    ) as di:
        kb = di.create_knowledge_base("Sync Retry KB")
        with pytest.raises(ExtractionError):
            di.upload_document(
                kb.id, b"<html><script>bad</script></html>", filename="broken.html"
            )
        failed = di.list_documents(kb.id, status="failed")
        assert len(failed) == 1
        Path(failed[0].file_path).write_text(
            "<html><p>Fixed sync doc</p></html>", encoding="utf-8"
        )
        retried = di.retry_document(failed[0].id, kb_id=kb.id)
        assert retried.status == "ready"
        with pytest.raises(ValidationError):
            di.retry_document(retried.id, kb_id=kb.id)
