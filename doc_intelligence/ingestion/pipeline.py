"""End-to-end document ingestion pipeline scoped to a Knowledge Base."""

from __future__ import annotations

import hashlib
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from sqlalchemy.ext.asyncio import AsyncSession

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
                session, knowledge_base_id, content_hash
            )
            if existing is not None:
                logger.info(
                    "Deduplicated upload '%s' in kb=%s (existing doc=%s)",
                    filename,
                    knowledge_base_id,
                    existing.id,
                )
                return existing, True

        doc_id = str(uuid.uuid4())
        stored_path = self.file_storage.save_bytes(
            knowledge_base_id, doc_id, filename, data
        )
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
        return doc, False

    def _extract_document_text(
        self, doc: Document, data: Optional[bytes]
    ) -> str:
        """Extract text from provided bytes or stored file path without retaining raw bytes."""
        if data is not None:
            return self.extractor.extract_bytes(data, doc.filename)
        if not doc.file_path or doc.file_path.startswith("memory://"):
            raise ValidationError(
                f"No buffered or stored file bytes available for '{doc.filename}'"
            )
        return self.extractor.extract_file(Path(doc.file_path))

    async def process_document_bytes(
        self,
        session: AsyncSession,
        *,
        kb: KnowledgeBase,
        doc: Document,
        data: Optional[bytes] = None,
        chunking_strategy: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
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
            text = self._extract_document_text(doc, data)
            data = None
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
                llm_provider=kb.llm_provider,
                llm_model=kb.llm_model,
                provider_registry=self._provider_registry,
                openai_client=self._openai_client,
                api_key=self.config.resolve_api_key(),
                base_url=self.config.openai_base_url,
            )
            chunks_data = await chunker.chunk_document(
                text, metadata=base_meta, strategy=chunking_strategy
            )
            del text
            if not chunks_data:
                raise ValidationError(f"No chunks produced for '{doc.filename}'")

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
            return len(chunk_rows)

        except Exception as exc:
            doc.status = "failed"
            doc.error_message = str(exc)
            await session.flush()
            logger.error(
                "Document ingestion failed for '%s' (doc=%s): %s",
                doc.filename,
                doc.id,
                exc,
                exc_info=True,
            )
            raise
