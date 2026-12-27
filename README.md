# doc-intelligence

[![CI](https://github.com/lokesh-rathore24/doc-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/lokesh-rathore24/doc-intelligence/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A lightweight Python SDK and optional FastAPI/Streamlit workspace for creating isolated **knowledge bases**, configuring **AI Agents**, ingesting multi-format documents, and running grounded semantic search and streaming chat over your knowledge.

- **Multi-Model Providers (`openai`, `gemini`, `anthropic`, & Ollama/Custom)**: Choose OpenAI (`gpt-4o-mini`, `o1`/`o3`/`o4`/`gpt-5`), Google Gemini, Anthropic Claude, local Ollama (`DocIntelligenceConfig.for_ollama()`), or any custom `BaseModelProvider` registered on `ProviderRegistry`.
- **Zero-infra or Bring-Your-Own Database & Vector Store**: Embedded SQLite + safe `VEC1` binary NumPy vector search out of the box, or configure PostgreSQL (`PgVectorStore` with HNSW), Qdrant (`QdrantVectorStore`), MySQL, an existing SQLAlchemy `AsyncEngine` / `async_sessionmaker`, or a custom `BaseVectorStore`.
- **Sync, Async & Agentic RAG SDKs**: `DocIntelligence`, `AsyncDocIntelligence`, hybrid dense + BM25 RRF search, pluggable rerankers, neighbor chunk stitching, conversational query rewriting, and multi-step tool-calling `agentic=True` Agents.
- **Layout-, Table-, OCR/Vision- & Schema-Aware Ingestion**: Block/page/section provenance across PDF, Markdown, TXT, CSV, JSON, YAML, RST, HTML, DOCX, and images, plus `extract_structured()`, `summarize_document()`, automatic enrichment (`auto_enrich`), and SHA-256 deduplication.
- **Evaluation, Observability & CLI**: Built-in `RAGEvaluator` (`Recall@K`, `MRR`, `NDCG@K`, faithfulness), `CallbackHandler` hooks + `latency_ms`, PEP 561 `py.typed`, and `doc-intel` CLI.
- **Optional extras**: Bundle-ready FastAPI REST API (`[server]`) with API-key auth & upload limits, Streamlit Studio UI (`[ui]`), and PostgreSQL/MySQL async drivers (`[postgres]`, `[mysql]`).

Requires **Python >= 3.9** and an API key for your chosen provider (`OPENAI_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, or a local server such as Ollama via `DocIntelligenceConfig.for_ollama()`).

<p align="center">
  <img src="docs/architecture_diagram.jpg" alt="Document Intelligence Architecture" width="900" />
</p>

---

## Installation

Install the library from PyPI or GitHub, or sync this repository locally using [`uv`](https://docs.astral.sh/uv/) (`uv.lock`):

```bash
# PyPI (once published)
pip install doc-intelligence

# Directly from GitHub
pip install "git+https://github.com/lokesh-rathore24/doc-intelligence.git"

# Local repository development with uv (core + server + ui + docx + dev)
uv sync --extra all
```

Optional feature extras:

```bash
pip install "doc-intelligence[docx]"      # .docx support via python-docx
pip install "doc-intelligence[postgres]"  # PostgreSQL async driver (asyncpg)
pip install "doc-intelligence[mysql]"     # MySQL/MariaDB async driver (aiomysql)
pip install "doc-intelligence[server]"    # FastAPI REST API (app.main)
pip install "doc-intelligence[ui]"        # Streamlit studio (streamlit_app.py)
pip install "doc-intelligence[dev]"       # pytest, httpx, pre-commit
pip install "doc-intelligence[all]"       # Package + docx + server + ui + dev
```

Set your provider API key(s):

```bash
export OPENAI_API_KEY="your-openai-api-key"
# and/or Google Gemini / Anthropic Claude:
export GEMINI_API_KEY="your-gemini-api-key"
export ANTHROPIC_API_KEY="your-anthropic-api-key"
```

---

## Quickstart

### Synchronous Client (`DocIntelligence`)

```python
from doc_intelligence import DocIntelligence, configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)

with DocIntelligence(database_url="sqlite+aiosqlite:///./data/knowledge.db") as di:
    # 1. Create a knowledge base
    kb = di.create_knowledge_base(
        "Product Docs",
        description="Technical manuals and platform guides",
        system_prompt="Answer concisely and cite the exact source document.",
    )

    # 2. Upload documents (file paths, bytes, streams, or raw text)
    di.upload_document(kb.id, "./sample_data/01_platform_overview.md")
    di.upload_text(kb.id, "Enterprise SLA guarantees 99.9% uptime.", title="sla.txt")

    # 3. Search chunks directly
    hits = di.search(kb.id, "Enterprise SLA uptime", limit=3)
    for chunk in hits.results:
        logger.info(
            "Hit score=%.2f source=%s text=%s",
            chunk.similarity_score,
            chunk.metadata["document_filename"],
            chunk.text,
        )

    # 4. Chat over the knowledge base
    reply = di.chat(kb.id, "What uptime does the Enterprise SLA guarantee?")
    logger.info("Reply: %s", reply.message.content)
    for src in reply.sources:
        logger.info(
            "Source: %s (chunk %d, score=%.2f)",
            src.document_filename,
            src.chunk_index,
            src.similarity_score,
        )

    # 5. Continue the conversation
    follow_up = di.chat(
        kb.id,
        "Summarize that in one sentence.",
        conversation_id=reply.conversation_id,
    )
    logger.info("Follow-up: %s", follow_up.message.content)

    # 6. Or create a reusable Agent bound to Knowledge Base(s)
    agent = di.create_agent(
        "SLA Specialist",
        system_prompt="You are a precise SLA specialist. Cite document names and exact percentages.",
        knowledge_base_id=kb.id,
        temperature=0.2,
    )
    agent_reply = di.chat_with_agent(agent.id, "What uptime is guaranteed?")
    logger.info("Agent reply: %s", agent_reply.message.content)
```

### Asynchronous Client & Streaming (`AsyncDocIntelligence`)

```python
import asyncio
from doc_intelligence import AsyncDocIntelligence, configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)

async def main():
    async with AsyncDocIntelligence() as di:
        kb = await di.create_knowledge_base("Contracts")
        await di.upload_document(kb.id, b"Payment terms are Net 30.", filename="terms.txt")

        tokens = []
        async for chunk in di.chat_stream(kb.id, "What are the payment terms?"):
            if chunk.delta:
                tokens.append(chunk.delta)
            if chunk.done:
                logger.info("Answer: %s", "".join(tokens))
                logger.info(
                    "Sources: %s",
                    [s.document_filename for s in (chunk.sources or [])],
                )

asyncio.run(main())
```

---

## Core API Reference

Both `DocIntelligence` and `AsyncDocIntelligence` expose the same methods (sync vs. `async`):

### Knowledge Bases

- `create_knowledge_base(name, *, description=None, system_prompt=None, embedding_provider=None, embedding_model=None, llm_provider=None, llm_model=None, chunk_size=None, chunk_overlap=None, min_chunk_size=None, chunking_strategy=None, metadata=None) -> KnowledgeBaseInfo`
  - Built-in providers: `"openai"` (defaults: `gpt-4o-mini`, `text-embedding-3-small`), `"gemini"` (defaults: `gemini-3.5-flash-lite`, `gemini-embedding-001`), and `"anthropic"` (default LLM: `claude-sonnet-4-20250514`), plus any custom provider registered on `provider_registry`. Provider is inferred automatically from common model prefixes (e.g. `gemini-2.5-pro` → `"gemini"`, `claude-sonnet-4-20250514` → `"anthropic"`).
- `list_knowledge_bases(*, limit=None, offset=0) -> list[KnowledgeBaseInfo]`
- `get_knowledge_base(kb_id) -> KnowledgeBaseInfo`
- `get_knowledge_base_by_name(name) -> KnowledgeBaseInfo | None`
- `update_knowledge_base(kb_id, **fields) -> KnowledgeBaseInfo`
- `reindex_knowledge_base(kb_id) -> list[DocumentInfo]` — re-chunks and re-embeds stored documents in the KB.
- `delete_knowledge_base(kb_id) -> None` — cascades across documents, chunks, embeddings, stored files, and conversations.

### Documents & Extraction

- `upload_document(kb_id, source, *, filename=None, metadata=None, chunking_strategy=None, deduplicate=True, ocr_strategy=None, vision_extraction=None, auto_enrich=False) -> DocumentInfo`
  - `source` accepts a `str`/`Path` to a local file, raw `bytes`, or a binary/text file-like stream.
  - Identical byte payloads in the same KB are deduplicated via SHA-256 by default (`deduplicated=True`).
- `upload_text(kb_id, text, *, title="note.txt", metadata=None, chunking_strategy=None, deduplicate=True) -> DocumentInfo`
- `ingest_directory(kb_id, directory, *, recursive=False, extensions=None, deduplicate=True, max_concurrency=4, on_error="raise") -> list[DocumentInfo]`
- `list_documents(kb_id, *, limit=None, offset=0, status=None) -> list[DocumentInfo]`
- `get_document(document_id, kb_id=None) -> DocumentInfo`
- `reprocess_document(document_id, kb_id=None, *, chunking_strategy=None, ocr_strategy=None, vision_extraction=None, auto_enrich=False) -> DocumentInfo`
- `retry_failed_documents(kb_id) -> list[DocumentInfo]`
- `summarize_document(document_id, kb_id=None, *, llm_provider=None, llm_model=None) -> DocumentSummaryResponse`
- `extract_structured(json_schema, *, document_id=None, text=None, instructions=None, response_model=None, llm_provider=None, llm_model=None)`
- `delete_document(document_id, kb_id=None) -> None`

### Agents

- `create_agent(name, *, system_prompt, description=None, knowledge_base_id=None, knowledge_base_ids=None, llm_provider=None, llm_model=None, temperature=None, max_tokens=None, use_knowledge_base=True, retrieval_limit=None, min_similarity_score=None, max_per_document=None, default_filters=None, metadata=None) -> AgentInfo`
- `list_agents(*, knowledge_base_id=None, limit=None, offset=0) -> list[AgentInfo]`
- `get_agent(agent_id) -> AgentInfo` / `get_agent_by_name(name) -> AgentInfo | None`
- `update_agent(agent_id, **fields) -> AgentInfo`
- `assign_knowledge_base(agent_id, kb_id) -> AgentInfo` / `unassign_knowledge_base(agent_id, kb_id) -> AgentInfo`
- `delete_agent(agent_id) -> None` — removes the agent while preserving existing conversation records (`agent_id=None`).
- `chat_with_agent(agent_id, messages, *, conversation_id=None, knowledge_base_id=None, use_knowledge_base=None, limit=None, min_score=None, max_per_document=None, filters=None, search_mode=None, rerank=False, expand_neighbors=0, rewrite_query=None, agentic=False, max_agent_steps=4, llm_provider=None, llm_model=None, max_tokens=None, temperature=None) -> ChatResponse`
- `chat_with_agent_stream(agent_id, messages, ...)` — streams `ChatStreamChunk` deltas using the agent's system prompt and assigned KB(s) (supports `agentic=True`).
- `list_agent_conversations(agent_id, *, limit=None, offset=0) -> list[ConversationSummary]`

### Search, Chat, Evaluation & Conversations

- `search(kb_id, query, *, limit=None, min_score=None, filters=None, max_per_document=None, search_mode=None, rerank=False, expand_neighbors=0) -> SearchResponse`
  - `search_mode`: `"vector"` | `"keyword"` | `"hybrid"` (RRF fusion of dense + BM25).
  - `filters` supports `document_id`, `document_ids`, `filename` / `document_filename`, `chunk_index`, or custom metadata keys with scalar equality, list membership, or operators (`$in`, `$nin`, `$gte`, `$lte`, `$gt`, `$lt`, `$ne`, `$contains`).
- `chat(kb_id, messages, *, agent_id=None, conversation_id=None, use_knowledge_base=True, limit=None, min_score=None, max_per_document=None, filters=None, search_mode=None, rerank=False, expand_neighbors=0, rewrite_query=None, llm_provider=None, llm_model=None, max_tokens=None, temperature=None) -> ChatResponse`
  - `messages` accepts a plain query `str` or a list of `ChatMessage` / `{"role": ..., "content": ...}` dicts. Returns `sources` (with `page_number`, `section_path`), `usage`, and `latency_ms`.
- `chat_stream(kb_id, messages, ...)` yields `ChatStreamChunk` deltas and a final chunk (`done=True`) containing `sources`, `usage`, `latency_ms`, and `conversation_id`.
- `evaluate(kb_id, cases, *, limit=5, min_score=0.0, search_mode="hybrid", evaluate_answers=False) -> EvalReport` — measures Recall@K, MRR, NDCG@K, and optional LLM faithfulness.
- `migrate_legacy_vectors(*, kb_id=None) -> int` — migrates legacy pickled embeddings to safe `VEC1` float32 format.
- `list_conversations(kb_id, *, limit=None, offset=0) -> list[ConversationSummary]`
- `get_conversation(conversation_id, kb_id=None, agent_id=None) -> ConversationDetail`
- `delete_conversation(conversation_id, kb_id=None, agent_id=None) -> None`

---

## Supported File Formats

| Format | Extensions | Notes |
| --- | --- | --- |
| PDF | `.pdf` | Extracted via `pdfplumber` (text + tables + page provenance) with `pypdfium2` fallback and optional OCR / Vision-LLM fallback |
| Text & Markup | `.md`, `.markdown`, `.txt`, `.csv`, `.json`, `.log`, `.rst`, `.yaml`, `.yml` | CSV batches preserve headers; Markdown preserves `#` section paths; UTF-8 with `latin-1` fallback |
| HTML | `.html`, `.htm` | Preserves heading breadcrumbs & tables while stripping `<script>`/`<style>` blocks |
| Word (optional) | `.docx` | Requires `doc-intelligence[docx]`; preserves headings & tables |
| Images | `.png`, `.jpg`, `.jpeg`, `.webp` | Extracted via optional OCR (`rapidocr_onnxruntime` / `pytesseract`) or Vision-LLM fallback |

Custom extractors can be registered on `AsyncDocIntelligence`:

```python
async_di.extractor.register(".xml", lambda data, filename: data.decode("utf-8"))
```

---

## Configuration

Configure via `DocIntelligenceConfig` or keyword arguments passed to `DocIntelligence(...)` / `AsyncDocIntelligence(...)`:

```python
from doc_intelligence import DocIntelligence, DocIntelligenceConfig

config = DocIntelligenceConfig(
    database_url="sqlite+aiosqlite:///./data/rag_pipeline.db",
    database_schema=None,               # Optional schema name (e.g. for PostgreSQL)
    database_engine_options={},         # Extra create_async_engine kwargs (pool_size, etc.)
    auto_create_tables=True,            # Set False if managing tables via Alembic
    storage_dir="./data/uploads",       # Set None to disable persisting raw bytes on disk
    openai_api_key="...",               # Defaults to OPENAI_API_KEY env var
    openai_base_url=None,               # Optional OpenAI-compatible endpoint URL
    gemini_api_key="...",               # Defaults to GEMINI_API_KEY / GOOGLE_API_KEY
    gemini_base_url="https://generativelanguage.googleapis.com/v1beta",
    anthropic_api_key="...",            # Defaults to ANTHROPIC_API_KEY
    anthropic_base_url="https://api.anthropic.com",
    default_embedding_provider="openai",  # "openai", "gemini", or custom registered provider
    default_llm_provider="openai",        # "openai", "gemini", "anthropic", or custom
    default_embedding_model="text-embedding-3-small",
    default_llm_model="gpt-4o-mini",
    default_chunking_strategy="recursive",  # "recursive" or "llm"
    default_chunk_size=2000,
    default_chunk_overlap=200,
    default_min_chunk_size=200,
    default_chunk_size_unit="chars",      # "chars" or "tokens"
    default_ocr_strategy="auto",          # "auto", "never", "ocr", or "vision"
    default_vision_extraction=False,
    default_search_mode="vector",         # "vector", "keyword", or "hybrid"
    default_rewrite_query=False,
    default_retrieval_limit=10,
    default_max_per_document=3,
    default_min_similarity_score=0.3,
    default_temperature=0.7,
    conversation_history_limit=10,
    max_context_tokens=None,              # Optional token budget for conversation history
    embedding_batch_size=100,
    vector_cache_max_kbs=64,              # LRU-bounded KB cache (set None for unlimited)
    allow_legacy_pickle_vectors=False,    # Reject unmigrated pickle vectors by default
    max_upload_bytes=52_428_800,          # 50 MiB FastAPI upload cap
    sql_echo=False,
    log_level="INFO",                     # DEBUG, INFO, WARNING, ERROR
    log_format="text",                    # "text" or "json"
)

# Quick preset for local Ollama:
ollama_cfg = DocIntelligenceConfig.for_ollama(
    llm_model="llama3.2",
    embedding_model="nomic-embed-text",
)

di = DocIntelligence(config)
```

Supported environment variables when using `DocIntelligenceConfig.from_env()`:
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`
- `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `GEMINI_BASE_URL`
- `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL`
- `DATABASE_URL` (default: `sqlite+aiosqlite:///./rag_pipeline.db`)
- `DOC_INTEL_DB_SCHEMA`, `DOC_INTEL_AUTO_CREATE_TABLES`, `DOC_INTEL_ENGINE_OPTIONS` (JSON object)
- `DOC_INTEL_STORAGE_DIR` (default: `./data/uploads`)
- `DOC_INTEL_VECTOR_CACHE_MAX_KBS` (default: `64`, or `none` to disable LRU eviction)
- `DOC_INTEL_ALLOW_LEGACY_PICKLE_VECTORS` (default: `false`)
- `DOC_INTEL_MAX_UPLOAD_BYTES` (default: `52428800`)
- `DEFAULT_EMBEDDING_PROVIDER`, `DEFAULT_LLM_PROVIDER`, `DEFAULT_EMBEDDING_MODEL`, `DEFAULT_LLM_MODEL`, `DEFAULT_CHUNKING_STRATEGY`
- `DOC_INTEL_CORS_ORIGINS`, `DOC_INTEL_API_KEY` (FastAPI CORS & Bearer / `X-API-Key` protection)
- `LOG_LEVEL` (default: `INFO`), `LOG_FORMAT` (`text` or `json`, default: `text`)

You can also inject custom `openai_client=`, `gemini_http_client=`, `anthropic_http_client=`, `provider_registry=`, `reranker=`, `callback_handler=`, or `vector_store=` (`PgVectorStore`, `QdrantVectorStore`, or custom `BaseVectorStore`) instances into `AsyncDocIntelligence` / `DocIntelligence`.

### Logging

As a library, `doc_intelligence` attaches a `NullHandler` to the `doc_intelligence` logger so your application stays in control of log routing. Use the helper to enable structured console or JSON logs in standalone scripts:

```python
from doc_intelligence import configure_logging

configure_logging(level="INFO", log_format="text")   # or log_format="json"
```

---

## Bring Your Own Database & Vector Store

`doc-intelligence` uses portable SQLAlchemy DDL (`LargeBinary`, length-bounded `String` columns, explicit foreign-key indexes) and works across SQLite, PostgreSQL, and MySQL/MariaDB.

### 1. Configure PostgreSQL, MySQL, or Custom SQLite URLs

Standard URLs such as `postgresql://...`, `postgres://...`, `mysql://...`, and `sqlite:///...` are normalized automatically by `normalize_async_database_url(...)` to async drivers (`postgresql+asyncpg://`, `mysql+aiomysql://`, `sqlite+aiosqlite://`), or you can pass an explicit driver URL (`postgresql+psycopg://...`):

```python
from doc_intelligence import AsyncDocIntelligence

di = AsyncDocIntelligence(
    database_url="postgresql+asyncpg://user:pass@localhost:5432/doc_intel",
    database_schema="knowledge",
    database_engine_options={"pool_size": 10, "max_overflow": 20},
)
```

### 2. Share Your Application's `AsyncEngine` or `async_sessionmaker`

Pass your existing `Database`, SQLAlchemy `AsyncEngine`, or `async_sessionmaker` directly into `AsyncDocIntelligence` (when an external `engine` or `session_factory` is supplied, `di.close()` leaves your engine open; note that synchronous `DocIntelligence` runs its own background event loop, so pass `database_url` / `database_engine_options` there instead):

```python
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from doc_intelligence import AsyncDocIntelligence, Base

engine = create_async_engine("postgresql+asyncpg://user:pass@localhost:5432/app_db")
session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

di = AsyncDocIntelligence(
    engine=engine,
    session_factory=session_factory,
    auto_create_tables=False,  # Manage schema yourself (e.g. via Alembic)
)
```

For Alembic migrations, import `Base` from `doc_intelligence` and set `target_metadata = Base.metadata`.

### 3. Plug In First-Party or Custom Vector Databases (`BaseVectorStore`)

Use the built-in `PgVectorStore` (PostgreSQL `pgvector`) or `QdrantVectorStore` adapters, or subclass `BaseVectorStore` and pass `vector_store=...`:

```python
from doc_intelligence import AsyncDocIntelligence, PgVectorStore, QdrantVectorStore, BaseVectorStore

# Option A: Native PostgreSQL pgvector (HNSW cosine index)
di = AsyncDocIntelligence(database_url="postgresql+asyncpg://...", vector_store=PgVectorStore())

# Option B: Qdrant REST service
di = AsyncDocIntelligence(vector_store=QdrantVectorStore(url="http://localhost:6333"))

# Option C: Custom BaseVectorStore
class MyVectorStore(BaseVectorStore):
    async def add_embeddings(self, session, knowledge_base_id, items): ...
    async def search(self, session, knowledge_base_id, query_embedding, limit=10, min_score=0.3, filters=None, max_per_document=None): ...
    async def delete_document(self, session, knowledge_base_id, document_id): ...
    async def delete_knowledge_base(self, session, knowledge_base_id): ...
```

---

## Exceptions

All library errors inherit from `DocIntelligenceError` and can be imported directly from `doc_intelligence`:

- `NotFoundError` — Knowledge base, document, or conversation does not exist.
- `ConflictError` — Duplicate knowledge base name.
- `ValidationError` — Invalid arguments, empty text, or cross-KB conversation mismatch.
- `UnsupportedFileError` — File extension has no registered extractor.
- `ExtractionError` — Document bytes could not be decoded or contain no extractable text.
- `ConfigurationError` — Missing API key for embeddings, LLM chunking, or chat.
- `ProviderError` — Upstream LLM or embedding provider returned an API/network error.

---

## Examples & Local Models (Ollama)

Runnable scripts are available in [examples/](examples):

- **[examples/quickstart.py](examples/quickstart.py)** — End-to-end synchronous KB creation, multi-format ingestion, search, and chat.
- **[examples/ollama_local.py](examples/ollama_local.py)** — Run 100% locally with [Ollama](https://ollama.com) using `openai_base_url="http://localhost:11434/v1"` (no paid API key required).
- **[examples/multi_kb_agents.py](examples/multi_kb_agents.py)** — Multi-KB Agents with cross-KB streaming and single-KB scoping.
- **[examples/custom_vector_store.py](examples/custom_vector_store.py)** — Implementing a custom `BaseVectorStore` backend.
- **[examples/llm_chunking_demo.py](examples/llm_chunking_demo.py)** — Standalone demo of recursive and LLM-based document chunking.

### CLI (`doc-intel`)

```bash
doc-intel ingest "Product Docs" ./sample_data --recursive
doc-intel search "Product Docs" "OAuth token refresh" --mode hybrid --limit 5
doc-intel ask "Product Docs" "How does OAuth token refresh work?" --mode hybrid
doc-intel reindex "Product Docs"
doc-intel migrate-vectors
doc-intel serve --host 0.0.0.0 --port 8000
```

---

## Optional Server & UI

This repository also ships an optional FastAPI REST service and an interactive **Streamlit Studio UI** built on top of `doc_intelligence`:

### FastAPI REST Server

Sync with `uv sync --extra server` (or `uv sync --extra all`) and start the backend:

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- Interactive OpenAPI docs are available at `http://localhost:8000/docs`.
- Configure the backend database and storage using `DATABASE_URL`, `DOC_INTEL_DB_SCHEMA`, `DOC_INTEL_AUTO_CREATE_TABLES`, `DOC_INTEL_ENGINE_OPTIONS`, `DOC_INTEL_STORAGE_DIR`, `LOG_LEVEL`, and `LOG_FORMAT`.
- Set `LOAD_SAMPLE_DATA=true` (optional `SAMPLE_KB_NAME`) to seed `./sample_data` into a knowledge base on startup.
- Or run via Docker Compose (`LOAD_SAMPLE_DATA=true docker compose up --build`), which persists SQLite/uploads under `./data`.
- See [docs/api_docs.md](docs/api_docs.md), [docs/design.md](docs/design.md), and [docs/setup_guide.md](docs/setup_guide.md) for endpoint details.

### Streamlit Studio (`streamlit_app.py`)

Sync with `uv sync --extra all` (or `pip install -r requirements.txt`), then launch either alongside a running FastAPI server or in single-command **embedded API mode**:

```bash
# Separate backend + UI:
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
uv run streamlit run streamlit_app.py

# Or single-command embedded mode (starts FastAPI in-process):
DOC_INTEL_EMBEDDED_API=true uv run streamlit run streamlit_app.py
```

Point the UI to an external backend via the sidebar **Server Connection** panel or `DOC_INTEL_API_URL` (defaults to `http://localhost:8000`). When deploying to **Streamlit Community Cloud**, `streamlit_app.py` automatically syncs `st.secrets` into environment variables and auto-starts the embedded FastAPI backend if `DOC_INTEL_API_URL` is not set (or set `DOC_INTEL_EMBEDDED_API = "true"` in Secrets). For persistent data across Streamlit Cloud restarts, configure an external PostgreSQL `DATABASE_URL`, set `DOC_INTEL_STORAGE_DIR = ""`, and uncomment `asyncpg` in [requirements.txt](requirements.txt).

<p align="center">
  <img src="docs/streamlit_chat.png" alt="Document Intelligence Studio — Chat Workspace" width="900" />
</p>

The Studio organizes workflows into five dedicated workspaces:

- **Chat** — Stream grounded answers in **Knowledge Base** or **Agent** mode with inline retrieval/model parameter controls, system prompt inspection, starter prompts, color-coded source citations, token usage pills, sidebar conversation history, and Markdown export.
- **Documents** — Drag-and-drop multi-format files (`.pdf`, `.md`, `.markdown`, `.txt`, `.csv`, `.json`, `.log`, `.rst`, `.yaml`, `.yml`, `.html`, `.htm`, `.docx`) or paste raw notes, toggle SHA-256 deduplication and background async indexing, and filter your document library.
- **Semantic Search** — Inspect raw vector retrieval with live tuning for `limit`, `min_score`, `max_per_document`, and document/file-type/JSON metadata filters before chatting.
- **Knowledge Bases** — Create, inspect, and edit isolated knowledge bases (system prompts, LLM providers/models, and chunking parameters) with confirmation-guarded deletion.
- **Agents** — Configure specialized AI Agents with custom personas, single- or multi-KB bindings, model overrides, and retrieval thresholds.

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Documents &amp; Ingestion</strong><br />
      <img src="docs/streamlit_documents.png" alt="Documents Workspace" width="430" />
    </td>
    <td align="center" width="50%">
      <strong>Semantic Search Playground</strong><br />
      <img src="docs/streamlit_search.png" alt="Semantic Search Workspace" width="430" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Knowledge Base Studio</strong><br />
      <img src="docs/streamlit_knowledge_bases.png" alt="Knowledge Base Studio" width="430" />
    </td>
    <td align="center" width="50%">
      <strong>AI Agent Studio</strong><br />
      <img src="docs/streamlit_agents.png" alt="AI Agent Studio" width="430" />
    </td>
  </tr>
</table>

---

## Development, Contributing & Security

```bash
uv sync --extra all
uv run pytest tests/ -v
```

The test suite mocks OpenAI/Gemini completions and embeddings deterministically and validates cross-dialect SQLAlchemy DDL offline, so tests run without requiring a live API key or external database server.

- See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, formatting (`pre-commit`), and pull request guidelines.
- See [CHANGELOG.md](CHANGELOG.md) for release notes.
- See [SECURITY.md](SECURITY.md) for vulnerability reporting and credential hygiene.

---

## License

Released under the [MIT License](LICENSE).
