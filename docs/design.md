# Document Intelligence Architecture & Design

## Layered Architecture

1. **Core Library (`doc_intelligence/`)**: Framework-agnostic Python SDK exposing `AsyncDocIntelligence` and a synchronous `DocIntelligence` facade (backed by a dedicated daemon `asyncio` loop thread). Uses explicit `Database` session lifecycles (`async with database.session()`) with no global request-middleware coupling, and attaches a `NullHandler` logger by default (`doc_intelligence/logging.py`).
2. **FastAPI REST Layer (`app/`)**: Thin HTTP wrapper (`app/main.py`, `app/api/routes.py`, `app/api/dependencies.py`, `app/api/models.py`) initializing a shared `AsyncDocIntelligence` instance via FastAPI `lifespan` and exposing Knowledge Base, Document, Search, Chat (including SSE streaming), and Agent endpoints under `/api/v1`.
3. **Streamlit Studio UI (`streamlit_app.py`, `ui/`)**: Interactive multi-workspace studio communicating with the FastAPI REST service over HTTP and SSE (`text/event-stream`). Organized into five workspaces (**Chat**, **Documents**, **Semantic Search**, **Knowledge Bases**, and **Agents**) via `ui/api.py`, `ui/components.py`, `ui/styles.py`, and `ui/views/`, supporting live `/health` status detection, Knowledge Base and Agent chat modes, retrieval/model parameter controls, multi-format & paste-text ingestion, semantic chunk inspection, KB/Agent CRUD with confirmation dialogs, conversation history management, citations, and token usage tracking.

---

## Core Package Modules (`doc_intelligence/`)

- **`client.py`**: `AsyncDocIntelligence` & `DocIntelligence` public SDK entrypoints
- **`config.py`**: `DocIntelligenceConfig` Pydantic settings and `from_env()` loader
- **`schemas.py`**: Shared Pydantic request/response models across SDK and REST API
- **`exceptions.py`**: Typed exception hierarchy rooted at `DocIntelligenceError` (`NotFoundError`, `ConflictError`, `ValidationError`, `UnsupportedFileError`, `ExtractionError`, `ConfigurationError`, `ProviderError`)
- **`logging.py`**: Idempotent `configure_logging()` (text or JSON), `get_logger()`, and `redact_database_url()`
- **`prompts.py`**: Default system prompt (`DEFAULT_SYSTEM_PROMPT`), grounded RAG prompt templates (`USER_MESSAGE_WITH_CONTEXT`, `USER_MESSAGE_NO_CONTEXT`), and `CHUNKING_PROMPT`
- **`providers/`**: Multi-model provider abstraction (`BaseModelProvider`, `ProviderRegistry`, `OpenAIProvider`, `GeminiProvider`)
- **`ingestion/`**: Extraction (`DocumentExtractor`), chunking (`Chunker`), batched embeddings (`EmbeddingService`), local byte storage (`LocalFileStorage`), and orchestration (`IngestionPipeline`)
- **`rag/`**: KB-scoped semantic retrieval (`SearchService`) and RAG/Agent chat & streaming (`RAGService`)
- **`repositories/`**: Async SQLAlchemy repositories (`KnowledgeBaseRepository`, `AgentRepository`, `DocumentRepository`, `ConversationRepository`)
- **`db/`**: Engine/session management (`Database`), portable ORM schema (`Base` + 8 models), and vector storage (`BaseVectorStore`, `VectorStore` / `SQLAlchemyVectorStore`)

---

## Data Model

The relational schema defines **8 tables** with string UUID primary keys and portable SQLAlchemy DDL (`Length`-bounded `String`, `Text`, `JSON`, `LargeBinary`):

- **`knowledge_bases`**: Isolated namespaces storing unique `name`, `description`, optional `system_prompt`, `embedding_provider`, `embedding_model`, `llm_provider`, `llm_model`, `chunk_size`, `chunk_overlap`, `min_chunk_size`, `chunking_strategy` (`recursive` or `llm`), and `meta_data`.
- **`agents`**: Configurable AI Agents storing unique `name`, `description`, required `system_prompt`, optional `llm_provider`/`llm_model`, `temperature`, `max_tokens`, `use_knowledge_base`, `retrieval_limit`, `min_similarity_score`, `max_per_document`, `default_filters`, and `meta_data`.
- **`agent_knowledge_bases`**: Ordered many-to-many association table (`agent_id`, `knowledge_base_id` composite PK, both `ON DELETE CASCADE`) linking Agents to zero, one, or multiple Knowledge Bases.
- **`documents`**: Scoped by `knowledge_base_id` (`ON DELETE CASCADE`), storing `filename`, `file_path`, `content_type`, `file_size`, `content_hash` (SHA-256 for per-KB deduplication when `status="ready"`), ingestion `status` (`pending`, `processing`, `ready`, `failed`), `error_message`, `uploaded_at`, and `meta_data`. Indexed on `(knowledge_base_id, content_hash)` and `(knowledge_base_id, filename)`.
- **`chunks`**: Text segments storing `document_id` (`ON DELETE CASCADE`), `knowledge_base_id` (`ON DELETE CASCADE`), `text`, `chunk_index`, and `meta_data`. Indexed on `(document_id, chunk_index)` and `knowledge_base_id`.
- **`embeddings`**: One-to-one with `chunks` (`chunk_id` `UNIQUE`, `ON DELETE CASCADE`), storing `model_name` and pickled `float32` NumPy arrays in `LargeBinary(16777215)` (`BLOB` on SQLite, `BYTEA` on PostgreSQL, `MEDIUMBLOB` on MySQL).
- **`conversations`**: Chat threads tracking `knowledge_base_id` (`ON DELETE CASCADE`, nullable for multi-KB or prompt-only agents), `agent_id` (`ON DELETE SET NULL`, retaining history when an agent is deleted), `title`, and `meta_data`.
- **`messages`**: Ordered chat turns (`conversation_id` `ON DELETE CASCADE`, indexed on `(conversation_id, created_at)`) storing `role` (`user`, `assistant`, `system`), `content`, and `meta_data` (assistant turns record `provider`, `model`, `sources`, and token `usage`).

---

## Multi-Model Provider Layer

- **`BaseModelProvider` (`doc_intelligence/providers/base.py`)**: Unified async contract for `embed()`, `chat_complete()`, `chat_stream()`, and `close()`.
- **`ProviderRegistry` (`doc_intelligence/providers/registry.py`)**: Resolves `(provider, model)` pairs globally, per Knowledge Base, per Agent, or per chat call. Automatically infers the provider from common model prefixes (`infer_provider_from_model` for `gemini-*`, `gpt-*`, `o1`/`o3`/`o4`, `text-embedding-*`, etc.).
- **`OpenAIProvider` (`doc_intelligence/providers/openai_provider.py`)**: Backed by `AsyncOpenAI`, supporting custom `openai_base_url` (OpenAI-compatible endpoints) and exponential backoff on `RateLimitError`. Defaults: `gpt-3.5-turbo` (LLM) and `text-embedding-3-small` (embeddings).
- **`GeminiProvider` (`doc_intelligence/providers/gemini_provider.py`)**: Backed by `httpx.AsyncClient` calling the Gemini `v1beta` REST API (`:batchEmbedContents`, `:generateContent`, `:streamGenerateContent?alt=sse`) with exponential backoff on HTTP 429/503 and transport errors. Defaults: `gemini-2.5-flash` (LLM) and `gemini-embedding-001` (embeddings).
- **Provider/Model Precedence**:
  - **KB Chat**: per-call `llm_provider`/`llm_model` -> KB `llm_provider`/`llm_model` -> global `ProviderRegistry` defaults.
  - **Agent Chat**: per-call override -> Agent `llm_provider`/`llm_model` -> single attached KB's `llm_provider`/`llm_model` (when scoped to 1 KB) -> global `ProviderRegistry` defaults.

---

## Custom Database & Vector Store Support

- **Database Connectivity (`doc_intelligence/db/database.py`)**:
  - Supports SQLite, PostgreSQL, and MySQL/MariaDB URLs, automatically normalizing sync-style prefixes (`postgresql://`, `postgres://`, `mysql://`, `sqlite://`) to async drivers (`postgresql+asyncpg://`, `mysql+aiomysql://`, `sqlite+aiosqlite://`) via `normalize_async_database_url()`.
  - Enables `PRAGMA foreign_keys=ON` on SQLite connections and uses `StaticPool` for `:memory:` databases.
  - Supports custom `database_engine_options`, `database_schema` (via SQLAlchemy `schema_translate_map`), `auto_create_tables=False` for external migrations (e.g., Alembic targeting `Base.metadata`), and passing an existing `AsyncEngine` or `async_sessionmaker` (which `close()` does not dispose).
- **Pluggable Vector Store (`doc_intelligence/db/vector_store.py`)**:
  - `BaseVectorStore` defines the abstract retrieval/storage contract (`add_embeddings`, `search`, `delete_document`, `delete_knowledge_base`) so external vector databases (such as pgvector, Qdrant, or Chroma) can be plugged in via `vector_store=...`.

---

## Ingestion, Search & RAG Flow

1. **Extraction (`doc_intelligence/ingestion/extractors.py`)**: `DocumentExtractor` provides a registry supporting `.pdf` (`pdfplumber` with `PyPDF2` fallback), `.md`/`.markdown`/`.txt`/`.csv`/`.json`/`.log`/`.rst`/`.yaml`/`.yml` (UTF-8 with `latin-1` fallback), `.html`/`.htm` (HTML parser stripping `<script>`/`<style>`/`<noscript>`), and optional `.docx` (`python-docx`). Custom extensions can be registered via `extractor.register(...)`.
2. **Raw Storage & Deduplication (`doc_intelligence/ingestion/file_storage.py`, `pipeline.py`)**: Files are SHA-256 hashed for per-KB deduplication against existing `ready` documents, and raw bytes are optionally persisted to `<storage_dir>/<kb_id>/<doc_id>_<safe_filename>` (or `memory://...` when `storage_dir=None`). FastAPI background uploads (`async_process=true`) use `schedule_document_upload()` + `process_pending_document()`.
3. **Chunking (`doc_intelligence/ingestion/chunking.py`)**: Supports fast deterministic structure/sentence-aware splitting (`strategy="recursive"`, default) or windowed LLM semantic chunking (`strategy="llm"`, processing windows up to `max(12000, chunk_size * 2)` chars through `ProviderRegistry` with `json_mode=True` and automatic fallback to `recursive` if retries fail).
4. **Streamed Batch Embeddings (`doc_intelligence/ingestion/embeddings.py`, `pipeline.py`)**: `IngestionPipeline` extracts text (flushing per-page `pdfplumber` caches), releases raw bytes and intermediate chunk dicts promptly, and streams embedding batches (`embedding_batch_size=100` by default) directly into `BaseVectorStore.add_embeddings`.
5. **KB-Partitioned Vector Search (`doc_intelligence/db/vector_store.py`)**: Default `VectorStore` (`SQLAlchemyVectorStore`) streams embeddings per `knowledge_base_id` into a single contiguous L2-normalized `float32` NumPy matrix under a bounded LRU cache (`vector_cache_max_kbs=64` by default), computes vectorized cosine similarity scaled to `[0, 1]` via `(cos + 1) / 2`, applies `min_score`, metadata/document filters (`document_id`, `document_ids`, `filename`/`document_filename`, and custom metadata keys), and enforces `max_per_document` diversity capping.
6. **RAG & Streaming Chat (`doc_intelligence/rag/chat.py`)**: Embeds the user query once per unique `(embedding_provider, embedding_model)` across target KBs, merges and sorts multi-KB hits by `similarity_score`, formats numbered context blocks and `SourceCitation` records, prepends windowed conversation history (`conversation_history_limit`), persists turns in `messages`, and executes either `chat_complete()` or SSE `chat_stream()`.
