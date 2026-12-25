"""End-to-end document ingestion pipeline scoped to a Knowledge Base."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from sqlalchemy.ext.asyncio import AsyncSession

from doc_intelligence.callbacks import CallbackHandler, emit_callback
from doc_intelligence.config import DocIntelligenceConfig
from doc_intelligence.db.models import Document, KnowledgeBase
from doc_intelligence.db.vector_store import BaseVectorStore
from doc_intelligence.exceptions import ValidationError
from doc_intelligence.ingestion.chunking import Chunker
from doc_intelligence.ingestion.embeddings import EmbeddingService
from doc_intelligence.ingestion.extractors import DocumentExtractor, infer_content_type
from doc_intelligence.ingestion.file_storage import LocalFileStorage
from doc_intelligence.providers.registry import ProviderRegistry
from doc_intelligence.repositories.document_repo import DocumentRepository
from doc_intelligence.repositories.knowledge_base_repo import KnowledgeBaseRepository

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Extracts, chunks, stores, and batch-embeds documents inside a knowledge base."""

    def __init__(
        self,
        *,
        config: DocIntelligenceConfig,
        kb_repo: KnowledgeBaseRepository,
        doc_repo: DocumentRepository,
        vector_store: BaseVectorStore,
        extractor: DocumentExtractor,
        embedding_service: EmbeddingService,
        file_storage: LocalFileStorage,
        provider_registry: Optional[ProviderRegistry] = None,
        openai_client=None,
        callback_handler: Optional[CallbackHandler] = None,
    ) -> None:
        self.config = config
        self.kb_repo = kb_repo
        self.doc_repo = doc_repo
        self.vector_store = vector_store
        self.extractor = extractor
        self.embedding_service = embedding_service
        self.file_storage = file_storage
        self._provider_registry = provider_registry
        self._openai_client = openai_client
        self.callback_handler = callback_handler

    async def create_pending_document(
        self,
        session: AsyncSession,
        *,
        knowledge_base_id: str,
        filename: str,
        data: bytes,
        metadata: Optional[Dict[str, Any]] = None,
        deduplicate: bool = True,
    ) -> Tuple[Document, bool]:
        """
        Validate upload, persist raw file, and create a Document record (status='pending').

        Returns (document, is_duplicate).
        """
        await self.kb_repo.get_or_raise(session, knowledge_base_id)

        if not data:
            raise ValidationError(f"Uploaded file '{filename}' is empty")
        if not self.extractor.supports(filename):
            # Trigger standard UnsupportedFileError cleanly before creating DB rows
            self.extractor.extract_bytes(b"", filename)

        content_hash = hashlib.sha256(data).hexdigest()
        if deduplicate:
            existing = await self.doc_repo.find_by_hash(
                session,
                knowledge_base_id,
                content_hash,
                statuses=("ready", "pending", "processing"),
            )
            if existing is not None:
                logger.info(
                    "Deduplicated upload '%s' in kb=%s (existing doc=%s, status=%s)",
                    filename,
                    knowledge_base_id,
                    existing.id,
                    existing.status,
                )
                return existing, True

        doc_id = str(uuid.uuid4())
        stored_path = await asyncio.to_thread(
            self.file_storage.save_bytes,
            knowledge_base_id,
            doc_id,
            filename,
            data,
        )
        try:
            doc = await self.doc_repo.create_document(
                session,
                document_id=doc_id,
                knowledge_base_id=knowledge_base_id,
                filename=filename,
                file_path=stored_path,
                content_type=infer_content_type(filename),
                file_size=len(data),
                content_hash=content_hash,
                status="pending",
                metadata=metadata,
            )
        except Exception:
            await asyncio.to_thread(self.file_storage.delete_file, stored_path)
            raise
        return doc, False

    async def process_document_bytes(
        self,
        session: AsyncSession,
        *,
        kb: KnowledgeBase,
        doc: Document,
        data: Optional[bytes] = None,
        chunking_strategy: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
        ocr_strategy: Optional[str] = None,
        vision_extraction: Optional[bool] = None,
        auto_enrich: bool = False,
    ) -> int:
        """Run extraction, chunking, chunk storage, and streamed batch embedding for an existing Document."""
        doc.status = "processing"
        doc.error_message = None
        await session.flush()
        logger.info(
            "Ingesting document '%s' (doc=%s, kb=%s, size=%s bytes)",
            doc.filename,
            doc.id,
            kb.id,
            len(data) if data is not None else doc.file_size,
        )

        try:
            raw_bytes = data
            if raw_bytes is None:
                if not doc.file_path or doc.file_path.startswith("memory://"):
                    raise ValidationError(
                        f"No buffered or stored file bytes available for '{doc.filename}'"
                    )
                raw_bytes = await asyncio.to_thread(Path(doc.file_path).read_bytes)

            eff_ocr = ocr_strategy or self.config.default_ocr_strategy
            eff_vision = (
                self.config.default_vision_extraction
                if vision_extraction is None
                else vision_extraction
            )
            vision_provider = None
            vision_model = None
            if eff_vision and self._provider_registry is not None:
                vp_name, vision_model = self._provider_registry.resolve_llm(
                    provider=kb.llm_provider, model=kb.llm_model
                )
                vision_provider = self._provider_registry.get(vp_name)

            extracted = await self.extractor.extract_document_async(
                raw_bytes,
                doc.filename,
                ocr_strategy=eff_ocr,
                vision_extraction=eff_vision,
                vision_provider=vision_provider,
                vision_model=vision_model,
            )
            data = None
            raw_bytes = None
            text = extracted.full_text

            file_ext = Path(doc.filename).suffix.lower().lstrip(".") or "txt"
            base_meta: Dict[str, Any] = {
                "source_file": doc.filename,
                "file_type": file_ext,
                "knowledge_base_id": kb.id,
                "document_id": doc.id,
            }
            if extra_metadata:
                base_meta.update(extra_metadata)

            chunker = Chunker(
                chunk_size=kb.chunk_size,
                chunk_overlap=kb.chunk_overlap,
                min_chunk_size=kb.min_chunk_size,
                strategy=chunking_strategy or kb.chunking_strategy,
                size_unit=self.config.default_chunk_size_unit,
                llm_provider=kb.llm_provider,
                llm_model=kb.llm_model,
                provider_registry=self._provider_registry,
                openai_client=self._openai_client,
                api_key=self.config.resolve_api_key(),
                base_url=self.config.openai_base_url,
            )
            chosen_strat = chunking_strategy or kb.chunking_strategy
            if chosen_strat == "llm":
                chunks_data = await chunker.chunk_document(
                    text,
                    metadata=base_meta,
                    strategy=chosen_strat,
                    blocks=extracted.blocks,
                )
            else:
                chunks_data = await asyncio.to_thread(
                    lambda: asyncio.run(
                        chunker.chunk_document(
                            text,
                            metadata=base_meta,
                            strategy=chosen_strat,
                            blocks=extracted.blocks,
                        )
                    )
                )
            if not chunks_data:
                raise ValidationError(f"No chunks produced for '{doc.filename}'")

            if extracted.metadata:
                doc.meta_data = {**(doc.meta_data or {}), **extracted.metadata}

            if auto_enrich and self._provider_registry is not None:
                from doc_intelligence.extraction import StructuredExtractor

                pname, mname = self._provider_registry.resolve_llm(
                    provider=kb.llm_provider, model=kb.llm_model
                )
                enrich_info = await StructuredExtractor().summarize_and_enrich(
                    text=text,
                    filename=doc.filename,
                    provider=self._provider_registry.get(pname),
                    model=mname,
                )
                doc.meta_data = {**(doc.meta_data or {}), "enrichment": enrich_info}

            del text
            del extracted

            chunk_rows = await self.doc_repo.add_chunks(
                session,
                document_id=doc.id,
                knowledge_base_id=kb.id,
                chunks_data=chunks_data,
            )
            del chunks_data

            batch_size = max(1, self.embedding_service.batch_size)
            for start in range(0, len(chunk_rows), batch_size):
                batch_rows = chunk_rows[start : start + batch_size]
                batch_texts = [c.text for c in batch_rows]
                batch_vectors = await self.embedding_service.generate_embeddings_batch(
                    batch_texts, model=kb.embedding_model, provider=kb.embedding_provider
                )
                items = [
                    (chunk_row.id, doc.id, vector, kb.embedding_model)
                    for chunk_row, vector in zip(batch_rows, batch_vectors)
                ]
                await self.vector_store.add_embeddings(session, kb.id, items)

            doc.status = "ready"
            doc.error_message = None
            await session.flush()
            logger.info(
                "Completed ingestion for '%s' (doc=%s, kb=%s, chunks=%d, emb=%s/%s)",
                doc.filename,
                doc.id,
                kb.id,
                len(chunk_rows),
                kb.embedding_provider,
                kb.embedding_model,
            )
            await emit_callback(
                self.callback_handler,
                "on_ingestion_end",
                kb_id=kb.id,
                document_id=doc.id,
                filename=doc.filename,
                chunk_count=len(chunk_rows),
                status="ready",
            )
            return len(chunk_rows)

        except Exception as exc:
            self.vector_store.invalidate_kb(kb.id)
            doc.status = "failed"
            doc.error_message = str(exc)
            if session.in_transaction():
                try:
                    await session.flush()
                except Exception:
                    pass
            await emit_callback(
                self.callback_handler,
                "on_ingestion_end",
                kb_id=kb.id,
                document_id=doc.id,
                filename=doc.filename,
                chunk_count=0,
                status="failed",
            )
            logger.error(
                "Document ingestion failed for '%s' (doc=%s): %s",
                doc.filename,
                doc.id,
                exc,
                exc_info=True,
            )
            raise
