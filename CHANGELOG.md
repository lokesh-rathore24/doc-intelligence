# Changelog

All notable changes to `doc-intelligence` are documented in this file.

## [0.3.0] - 2026-12-25

### Security & Reliability
- Replaced `pickle` vector serialization with binary `VEC1` length-prefixed `float32` encoding (`allow_legacy_pickle_vectors=False` by default, plus `migrate_legacy_vectors()` helper and `doc-intel migrate-vectors` CLI command).
- Clipped vector cosine similarity to `[0.0, 1.0]` (`np.clip(raw_sims, 0.0, 1.0)`) so orthogonal and opposite vectors score `0.0` instead of `0.5`.
- Added per-KB `asyncio.Lock` synchronization and `(count, max_created_at)` DB staleness validation to `VectorStore` caches, plus embedding dimension checks.
- Persisted streaming chat turns atomically only upon stream completion, preventing orphan user turns on mid-stream errors.
- Offloaded CPU/disk ingestion extraction and local byte storage via `asyncio.to_thread`, added KB creation field validation, replaced `PyPDF2` usage with `pypdfium2`, replaced deprecated `datetime.utcnow()`, and added configurable CORS (`DOC_INTEL_CORS_ORIGINS`), optional `DOC_INTEL_API_KEY` authentication, chunked upload limits (`DOC_INTEL_MAX_UPLOAD_BYTES` / HTTP 413), and reference-ID HTTP 500 redaction in FastAPI.

### Added
- **Extensible Providers**: Added `AnthropicProvider`, open custom provider registration on `ProviderRegistry`, `DocIntelligenceConfig.for_ollama()`, OpenAI reasoning model (`o1`/`o3`/`o4`/`gpt-5`) support, Gemini `<=100` embed batch chunking + `SAFETY` finish-reason handling, and updated OpenAI default LLM to `gpt-4o-mini`.
- **Layout-, Table- & Vision-Aware Document Intelligence**: Page/section provenance on `SourceCitation` (`page_number`, `section_path`), PDF tables + `pypdfium2` rendering, CSV header-repeating batches, HTML/DOCX/Markdown heading breadcrumbs, optional OCR and Vision-LLM image/PDF fallback, and `StructuredExtractor` (`extract_structured()`, `summarize_document()`, `auto_enrich`).
- **Hybrid Retrieval & Grounded RAG**: `BM25SearchIndex` + Reciprocal Rank Fusion (`search_mode="hybrid"` / `"keyword"` / `"vector"`), pluggable rerankers (`LexicalOverlapReranker`, `LLMReranker`, `CohereReranker`), neighbor expansion (`expand_neighbors`), conversational query rewriting (`rewrite_query`), token-budget history trimming (`max_context_tokens`), and metadata operators (`$in`, `$nin`, `$gte`, `$lte`, `$gt`, `$lt`, `$ne`, `$contains`).
- **Production Operations & Tooling**: `PgVectorStore` & `QdrantVectorStore` adapters, `reprocess_document()`, `retry_failed_documents()`, `reindex_knowledge_base()`, concurrent `ingest_directory()`, pagination (`limit`, `offset`, `status`), `AgenticRAGRunner` (`agentic=True`), `CallbackHandler` telemetry + `latency_ms`, `RAGEvaluator` (`evaluate()`), `doc-intel` CLI, `py.typed` marker, and non-root `Dockerfile`.

## [0.2.0] - 2026-12-23

### Added
- **Standalone Python SDK (`doc_intelligence`)**: Framework-agnostic `AsyncDocIntelligence` and synchronous `DocIntelligence` clients with explicit `Database` session lifecycle.
- **Multi-Knowledge-Base Isolation**: Isolated namespaces (`knowledge_bases`) with per-KB system prompts, chunking configuration, vector caches, and conversation histories.
- **Configurable AI Agents**: Named `Agent` entities with custom `system_prompt`, model/temperature/retrieval defaults, `default_filters`, and many-to-many KB links (`agent_knowledge_bases`), supporting cross-KB retrieval merging and single-KB scoping.
- **Multi-Model Provider Layer (`openai` & `gemini`)**: `ProviderRegistry` with `OpenAIProvider` (`AsyncOpenAI` + custom `openai_base_url`) and `GeminiProvider` (`httpx` against Gemini `v1beta` REST API), model-prefix inference, and rate-limit retries.
- **Bring-Your-Own Database & Vector Store**: Cross-dialect SQLAlchemy support (SQLite, PostgreSQL, MySQL/MariaDB), URL driver normalization (`normalize_async_database_url`), `schema_translate_map`, external `AsyncEngine` / `async_sessionmaker` sharing, and pluggable `BaseVectorStore`.
- **Multi-Format Ingestion**: Built-in extractors for `.pdf`, `.md`/`.markdown`, `.txt`, `.csv`, `.json`, `.log`, `.rst`, `.yaml`, `.yml`, `.html`/`.htm`, and optional `.docx`, plus SHA-256 per-KB deduplication and `recursive` / `llm` chunking strategies.
- **Centralized Logging**: Library-safe `NullHandler` default with `configure_logging()` (`text` or `json` format) and `redact_database_url()`.
- **Optional FastAPI Server & Streamlit UI**: Versioned `/api/v1` REST API (`app/`), SSE streaming, FastAPI `BackgroundTasks` async ingestion, Docker/Compose setup, and interactive Studio UI (`streamlit_app.py`).
- **Developer Tooling & Examples**: MIT `LICENSE`, runnable `examples/` (quickstart, Ollama local, multi-KB agents, custom vector store), GitHub Actions CI & PyPI release workflows, and updated architecture/ERD documentation in `docs/`.
