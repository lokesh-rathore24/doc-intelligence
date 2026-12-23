# Changelog

All notable changes to `doc-intelligence` are documented in this file.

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
