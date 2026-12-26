# Document Intelligence Architecture & Design

## Layered Architecture

1. **Core Library (`doc_intelligence/`)**: Framework-agnostic Python SDK exposing `AsyncDocIntelligence` and a synchronous `DocIntelligence` facade (backed by a dedicated daemon `asyncio` loop thread). Uses explicit `Database` session lifecycles (`async with database.session()`) with no global request-middleware coupling, and attaches a `NullHandler` logger by default (`doc_intelligence/logging.py`).
2. **FastAPI REST Layer (`app/`)**: Thin HTTP wrapper (`app/main.py`, `app/api/routes.py`, `app/api/dependencies.py`, `app/api/models.py`) initializing a shared `AsyncDocIntelligence` instance via FastAPI `lifespan` and exposing Knowledge Base, Document, Search, Chat (including SSE streaming), and Agent endpoints under `/api/v1`.
3. **Streamlit Studio UI (`streamlit_app.py`, `ui/`)**: Interactive multi-workspace studio communicating with the FastAPI REST service over HTTP and SSE (`text/event-stream`). Organized into five workspaces (**Chat**, **Documents**, **Semantic Search**, **Knowledge Bases**, and **Agents**) via `ui/api.py`, `ui/components.py`, `ui/styles.py`, and `ui/views/`, supporting live `/health` status detection, Knowledge Base and Agent chat modes, retrieval/model parameter controls, multi-format & paste-text ingestion, semantic chunk inspection, KB/Agent CRUD with confirmation dialogs, conversation history management, citations, and token usage tracking.

---

## Core Package Modules (`doc_intelligence/`)

- **`client.py`**: `AsyncDocIntelligence` & `DocIntelligence` public SDK entrypoints
- **`config.py`**: `DocIntelligenceConfig` Pydantic settings, `from_env()`, and `for_ollama()` presets
- **`schemas.py`**: Shared Pydantic request/response models across SDK and REST API (including `SourceCitation` page/section provenance, `latency_ms`, and structured extraction models)
- **`utils.py`**: Shared UTC timestamp, tokenization, and metadata operator matching helpers (`$in`, `$nin`, `$gte`, `$lte`, `$gt`, `$lt`, `$ne`, `$contains`)
- **`callbacks.py`**: `CallbackHandler` observability hooks and sync/async event dispatcher
- **`cli.py`**: `doc-intel` CLI (`ingest`, `search`, `ask`, `reindex`, `migrate-vectors`, `serve`)
- **`exceptions.py`**: Typed exception hierarchy rooted at `DocIntelligenceError` (`NotFoundError`, `ConflictError`, `ValidationError`, `UnsupportedFileError`, `ExtractionError`, `ConfigurationError`, `ProviderError`)
- **`logging.py`**: Idempotent `configure_logging()` (text or JSON), `get_logger()`, and `redact_database_url()`
- **`prompts.py`**: Default system prompt (`DEFAULT_SYSTEM_PROMPT`), grounded RAG prompt templates (`USER_MESSAGE_WITH_CONTEXT`, `USER_MESSAGE_NO_CONTEXT`), and `CHUNKING_PROMPT`
- **`providers/`**: Extensible multi-model provider registry (`BaseModelProvider`, `ProviderRegistry`, `OpenAIProvider`, `GeminiProvider`, `AnthropicProvider`)
- **`ingestion/`**: Block/page/table/vision extraction (`DocumentExtractor`, `ExtractedDocument`), structure/token chunking (`Chunker`), batched embeddings (`EmbeddingService`), local byte storage (`LocalFileStorage`), and orchestration (`IngestionPipeline`)
- **`extraction/`**: Schema-driven structured JSON extraction and automatic document enrichment (`StructuredExtractor`)
- **`rag/`**: Hybrid dense + BM25 RRF retrieval (`SearchService`, `BM25SearchIndex`, `reciprocal_rank_fusion`), pluggable reranking (`BaseReranker`, `LexicalOverlapReranker`, `LLMReranker`, `CohereReranker`), query rewriting & token-budgeted RAG chat (`RAGService`), and multi-step tool-calling agents (`AgenticRAGRunner`)
- **`evaluation/`**: Offline retrieval & groundedness evaluation (`RAGEvaluator`, `EvalCase`, `EvalReport` — Recall@K, MRR, NDCG@K, optional LLM faithfulness)
- **`repositories/`**: Async SQLAlchemy repositories (`KnowledgeBaseRepository`, `AgentRepository`, `DocumentRepository`, `ConversationRepository`) with pagination and neighbor chunk lookups
- **`db/`**: Engine/session management (`Database`), portable ORM schema (`Base` + 8 models), safe `VEC1` binary vector store (`VectorStore`), and native `PgVectorStore` / `QdrantVectorStore` adapters (`db/backends.py`)

---

## Data Model

The relational schema defines **8 tables** with string UUID primary keys and portable SQLAlchemy DDL (`Length`-bounded `String`, `Text`, `JSON`, `LargeBinary`):

- **`knowledge_bases`**: Isolated namespaces storing unique `name`, `description`, optional `system_prompt`, `embedding_provider`, `embedding_model`, `llm_provider`, `llm_model`, `chunk_size`, `chunk_overlap`, `min_chunk_size`, `chunking_strategy` (`recursive` or `llm`), and `meta_data` (default LLM model: `gpt-4o-mini`).
- **`agents`**: Configurable AI Agents storing unique `name`, `description`, required `system_prompt`, optional `llm_provider`/`llm_model`, `temperature`, `max_tokens`, `use_knowledge_base`, `retrieval_limit`, `min_similarity_score`, `max_per_document`, `default_filters`, and `meta_data`.
- **`agent_knowledge_bases`**: Ordered many-to-many association table (`agent_id`, `knowledge_base_id` composite PK, both `ON DELETE CASCADE`) linking Agents to zero, one, or multiple Knowledge Bases.
- **`documents`**: Scoped by `knowledge_base_id` (`ON DELETE CASCADE`), storing `filename`, `file_path`, `content_type`, `file_size`, `content_hash` (SHA-256 for per-KB deduplication when `status="ready"`), ingestion `status` (`pending`, `processing`, `ready`, `failed`), `error_message`, `uploaded_at`, and `meta_data`. Indexed on `(knowledge_base_id, content_hash)` and `(knowledge_base_id, filename)`.
- **`chunks`**: Text segments storing `document_id` (`ON DELETE CASCADE`), `knowledge_base_id` (`ON DELETE CASCADE`), `text`, `chunk_index`, and `meta_data`. Indexed on `(document_id, chunk_index)` and `knowledge_base_id`.
- **`embeddings`**: One-to-one with `chunks` (`chunk_id` `UNIQUE`, `ON DELETE CASCADE`), storing `model_name` and `VEC1` length-prefixed `float32` vector bytes (`b"VEC1" + uint32 dims + raw float32`) in `LargeBinary(16777215)` (`BLOB` on SQLite, `BYTEA` on PostgreSQL, `MEDIUMBLOB` on MySQL). Legacy pickle rows are rejected by default (`allow_legacy_pickle_vectors=False`) and convertible via `migrate_legacy_vectors()`.
- **`conversations`**: Chat threads tracking `knowledge_base_id` (`ON DELETE CASCADE`, nullable for multi-KB or prompt-only agents), `agent_id` (`ON DELETE SET NULL`, retaining history when an agent is deleted), `title`, and `meta_data`.
- **`messages`**: Ordered chat turns (`conversation_id` `ON DELETE CASCADE`, indexed on `(conversation_id, created_at)`) storing `role` (`user`, `assistant`, `system`), `content`, and `meta_data` (assistant turns record `provider`, `model`, `sources`, and token `usage`).

---

## Multi-Model Provider Layer

- **`BaseModelProvider` (`doc_intelligence/providers/base.py`)**: Unified async contract for `embed()`, `chat_complete()`, `chat_stream()`, `chat_complete_with_tools()`, `describe_images()`, and `close()`, along with capability flags (`supports_vision`, `supports_tools`, `max_embed_batch_size`).
- **`ProviderRegistry` (`doc_intelligence/providers/registry.py`)**: Extensible registry resolving arbitrary `(provider, model)` pairs globally, per Knowledge Base, per Agent, or per chat call. Automatically infers built-in providers from model prefixes (`infer_provider_from_model` for `gemini-*`, `claude-*`, `gpt-*`, `o1`/`o3`/`o4`/`gpt-5`, `text-embedding-*`, etc.).
- **`OpenAIProvider` (`doc_intelligence/providers/openai_provider.py`)**: Backed by `AsyncOpenAI`, supporting custom `openai_base_url` (e.g., Ollama via `DocIntelligenceConfig.for_ollama()`), reasoning model handling (`o1`/`o3`/`o4`/`gpt-5`), vision, tool-calling, structured JSON schema outputs, and exponential backoff on rate limits and transient stream errors. Defaults: `gpt-4o-mini` (LLM) and `text-embedding-3-small` (embeddings).
- **`GeminiProvider` (`doc_intelligence/providers/gemini_provider.py`)**: Backed by `httpx.AsyncClient` calling the Gemini `v1beta` REST API (`:batchEmbedContents` auto-chunked at `<=100` texts, `:generateContent`, `:streamGenerateContent?alt=sse`) with tool calling, vision inputs, safety-block detection, and exponential backoff. Defaults: `gemini-3.5-flash-lite` (LLM) and `gemini-embedding-001` (embeddings).
- **`AnthropicProvider` (`doc_intelligence/providers/anthropic_provider.py`)**: Backed by `httpx.AsyncClient` calling the Anthropic `/v1/messages` REST API (chat, SSE streaming, tool calling, vision, structured JSON extraction). Default: `claude-sonnet-4-20250514`.
- **Provider/Model Precedence**:
  - **KB Chat**: per-call `llm_provider`/`llm_model` -> KB `llm_provider`/`llm_model` -> global `ProviderRegistry` defaults.
  - **Agent Chat**: per-call override -> Agent `llm_provider`/`llm_model` -> single attached KB's `llm_provider`/`llm_model` (when scoped to 1 KB) -> global `ProviderRegistry` defaults.

---

## Custom Database & Vector Store Support

- **Database Connectivity (`doc_intelligence/db/database.py`)**:
  - Supports SQLite, PostgreSQL, and MySQL/MariaDB URLs, automatically normalizing sync-style prefixes (`postgresql://`, `postgres://`, `mysql://`, `sqlite://`) to async drivers (`postgresql+asyncpg://`, `mysql+aiomysql://`, `sqlite+aiosqlite://`) via `normalize_async_database_url()`.
  - Enables `PRAGMA foreign_keys=ON` on SQLite connections and uses `StaticPool` for `:memory:` databases.
  - Supports custom `database_engine_options`, `database_schema` (via SQLAlchemy `schema_translate_map`), `auto_create_tables=False` for external migrations (e.g., Alembic targeting `Base.metadata`), and passing an existing `AsyncEngine` or `async_sessionmaker` (which `close()` does not dispose).
- **Pluggable Vector Store (`doc_intelligence/db/vector_store.py`, `backends.py`)**:
  - `BaseVectorStore` defines the abstract retrieval/storage contract (`add_embeddings`, `search`, `delete_document`, `delete_knowledge_base`).
  - First-party adapters `PgVectorStore` (PostgreSQL `vector` extension + HNSW index) and `QdrantVectorStore` (Qdrant REST API) are included alongside the zero-infra `VectorStore` (`SQLAlchemyVectorStore`).

---

## Ingestion, Search & RAG Flow

1. **Block/Page/Table/Vision Extraction (`doc_intelligence/ingestion/extractors.py`)**: `DocumentExtractor` produces structured `ExtractedDocument` / `ExtractedBlock` payloads with `page_number` and `section_path` provenance across `.pdf` (`pdfplumber` tables + text with `pypdfium2` fallback), `.md`/`.markdown`, `.csv` (header-repeating row batches), `.json`/`.yaml`/`.yml`, `.txt`/`.log`/`.rst`, `.html`/`.htm` (heading hierarchy & tables), optional `.docx`, and images (`.png`, `.jpg`, `.jpeg`, `.webp`). Supports optional OCR (`rapidocr_onnxruntime` / `pytesseract`) and Vision-LLM fallback for scanned PDFs/images. Custom extensions can be registered via `extractor.register(...)`.
2. **Raw Storage, Deduplication & Reindexing (`doc_intelligence/ingestion/file_storage.py`, `pipeline.py`, `client.py`)**: Files are SHA-256 hashed for per-KB deduplication against existing `ready` documents, and raw bytes are optionally persisted to `<storage_dir>/<kb_id>/<doc_id>_<safe_filename>` (or `memory://...` when `storage_dir=None`). Supports `reprocess_document()`, `retry_failed_documents()`, `reindex_knowledge_base()`, and concurrent `ingest_directory(..., max_concurrency=..., on_error=...)`.
3. **Chunking & Structured Enrichment (`doc_intelligence/ingestion/chunking.py`, `extraction/structured.py`)**: `Chunker` supports code-fence-aware Markdown header splitting, block provenance preservation, sentence-boundary overlap, `tokens`/`chars` units (`default_chunk_size_unit`), and windowed `llm` semantic chunking. Optional `auto_enrich=True` attaches summary, document type, language, and key topics via `StructuredExtractor`.
4. **Streamed Batch Embeddings (`doc_intelligence/ingestion/embeddings.py`, `pipeline.py`)**: `IngestionPipeline` runs extraction off the event loop (`asyncio.to_thread`), checks embedding dimension consistency, and streams embedding batches directly into `BaseVectorStore.add_embeddings`.
5. **Hybrid Retrieval & Reranking (`doc_intelligence/db/vector_store.py`, `rag/hybrid.py`, `rag/reranker.py`, `rag/search.py`)**: `VectorStore` guards per-KB NumPy caches with asyncio locks and `(count, max_created_at)` DB staleness fingerprints, clips cosine similarity to `[0.0, 1.0]`, and supports metadata operators (`$in`, `$nin`, `$gte`, `$lte`, `$gt`, `$lt`, `$ne`, `$contains`). `SearchService` fuses dense results with `BM25SearchIndex` via `reciprocal_rank_fusion` (`hybrid` mode), applies optional `BaseReranker` scoring (`rerank=True`), and stitches surrounding chunks (`expand_neighbors`).
6. **RAG, Streaming & Agentic Execution (`doc_intelligence/rag/chat.py`, `rag/agent_runner.py`)**: Applies optional conversational query rewriting (`rewrite_query=True`) and token-budget history trimming (`max_context_tokens`), fuses multi-KB agent hits via RRF, persists turns atomically (never saving orphaned user prompts if streaming fails), executes single-shot or multi-step tool-calling agent loops (`agentic=True`, `max_agent_steps`), and records `CallbackHandler` telemetry and `latency_ms`.
