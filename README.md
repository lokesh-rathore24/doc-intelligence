# doc-intelligence

A Python package for creating isolated **knowledge bases**, ingesting multi-format documents, and running grounded semantic search and AI chat over your knowledge.

- **Zero-infra or Bring-Your-Own Database**: Embedded SQLite + NumPy KB-partitioned cosine similarity search out of the box, or configure PostgreSQL, MySQL, an existing SQLAlchemy `AsyncEngine` / `async_sessionmaker`, and a custom `BaseVectorStore`.
- **Sync & Async SDKs**: `DocIntelligence` for scripts/notebooks and `AsyncDocIntelligence` for async apps and streaming.
- **Multi-Knowledge-Base isolation**: Separate namespaces with per-KB system prompts, models, chunking settings, vector indices, and conversation histories.
- **Multi-format ingestion**: Built-in extraction for PDF, Markdown, TXT, CSV, JSON, YAML, RST, HTML, and optional DOCX, with SHA-256 content deduplication.
- **Optional extras**: Bundle-ready FastAPI REST API (`[server]`), Streamlit UI (`[ui]`), and PostgreSQL/MySQL async drivers (`[postgres]`, `[mysql]`).

Requires **Python >= 3.9** and an OpenAI (or OpenAI-compatible) API key for embeddings, LLM chunking, and chat completions.

---

## Installation

Install from source or PyPI-style extras defined in [pyproject.toml](pyproject.toml):

```bash
# Core package
pip install doc-intelligence

# Or install locally from this repository
pip install -e .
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

Set your API key:

```bash
export OPENAI_API_KEY="your-openai-api-key"
```

---

## Quickstart

### Synchronous Client (`DocIntelligence`)

```python
from doc_intelligence import DocIntelligence

with DocIntelligence(database_url="sqlite+aiosqlite:///./data/knowledge.db") as di:
    # 1. Create a knowledge base
    kb = di.create_knowledge_base(
        "Product Docs",
        description="Technical manuals and integration guides",
        system_prompt="Answer concisely and cite the exact source document.",
    )

    # 2. Upload documents (file paths, bytes, streams, or raw text)
    di.upload_document(kb.id, "./sample_data/00_Integration_Overview.md")
    di.upload_text(kb.id, "Enterprise SLA guarantees 99.9% uptime.", title="sla.txt")

    # 3. Search chunks directly
    hits = di.search(kb.id, "Enterprise SLA uptime", limit=3)
    for chunk in hits.results:
        print(chunk.similarity_score, chunk.metadata["document_filename"], chunk.text)

    # 4. Chat over the knowledge base
    reply = di.chat(kb.id, "What uptime does the Enterprise SLA guarantee?")
    print(reply.message.content)
    for src in reply.sources:
        print(f"- {src.document_filename} (chunk {src.chunk_index}, score={src.similarity_score:.2f})")

    # 5. Continue the conversation
    follow_up = di.chat(
        kb.id,
        "Summarize that in one sentence.",
        conversation_id=reply.conversation_id,
    )
    print(follow_up.message.content)
```

### Asynchronous Client & Streaming (`AsyncDocIntelligence`)

```python
import asyncio
from doc_intelligence import AsyncDocIntelligence

async def main():
    async with AsyncDocIntelligence() as di:
        kb = await di.create_knowledge_base("Contracts")
        await di.upload_document(kb.id, b"Payment terms are Net 30.", filename="terms.txt")

        async for chunk in di.chat_stream(kb.id, "What are the payment terms?"):
            if chunk.delta:
                print(chunk.delta, end="", flush=True)
            if chunk.done:
                print("\nSources:", [s.document_filename for s in (chunk.sources or [])])

asyncio.run(main())
```

---

## Core API Reference

Both `DocIntelligence` and `AsyncDocIntelligence` expose the same methods (sync vs. `async`):

### Knowledge Bases

- `create_knowledge_base(name, *, description=None, system_prompt=None, embedding_model=None, llm_model=None, chunk_size=None, chunk_overlap=None, min_chunk_size=None, chunking_strategy=None, metadata=None) -> KnowledgeBaseInfo`
- `list_knowledge_bases() -> list[KnowledgeBaseInfo]`
- `get_knowledge_base(kb_id) -> KnowledgeBaseInfo`
- `get_knowledge_base_by_name(name) -> KnowledgeBaseInfo | None`
- `update_knowledge_base(kb_id, **fields) -> KnowledgeBaseInfo`
- `delete_knowledge_base(kb_id) -> None` — cascades across documents, chunks, embeddings, stored files, and conversations.

### Documents

- `upload_document(kb_id, source, *, filename=None, metadata=None, chunking_strategy=None, deduplicate=True) -> DocumentInfo`
  - `source` accepts a `str`/`Path` to a local file, raw `bytes`, or a binary/text file-like stream.
  - Identical byte payloads in the same KB are deduplicated via SHA-256 by default (`deduplicated=True`).
- `upload_text(kb_id, text, *, title="note.txt", metadata=None, chunking_strategy=None, deduplicate=True) -> DocumentInfo`
- `ingest_directory(kb_id, directory, *, recursive=False, extensions=None, deduplicate=True) -> list[DocumentInfo]`
- `list_documents(kb_id) -> list[DocumentInfo]`
- `get_document(document_id, kb_id=None) -> DocumentInfo`
- `delete_document(document_id, kb_id=None) -> None`

### Search, Chat & Conversations

- `search(kb_id, query, *, limit=None, min_score=None, filters=None, max_per_document=None) -> SearchResponse`
  - `filters` supports `document_id`, `document_ids`, `filename` / `document_filename`, `file_type`, or any custom chunk metadata key.
- `chat(kb_id, messages, *, conversation_id=None, use_knowledge_base=True, limit=None, min_score=None, max_per_document=None, filters=None, max_tokens=None, temperature=None) -> ChatResponse`
  - `messages` accepts a plain query `str` or a list of `ChatMessage` / `{"role": ..., "content": ...}` dicts.
  - Set `use_knowledge_base=False` for direct LLM chat without retrieval.
- `chat_stream(kb_id, messages, ...)` yields `ChatStreamChunk` deltas and a final chunk (`done=True`) containing `sources`, `usage`, and `conversation_id`.
- `list_conversations(kb_id) -> list[ConversationSummary]`
- `get_conversation(conversation_id, kb_id=None) -> ConversationDetail`
- `delete_conversation(conversation_id, kb_id=None) -> None`

---

## Supported File Formats

| Format | Extensions | Notes |
| --- | --- | --- |
| PDF | `.pdf` | Extracted via `pdfplumber` with `PyPDF2` fallback |
| Text & Markup | `.md`, `.markdown`, `.txt`, `.csv`, `.json`, `.log`, `.rst`, `.yaml`, `.yml` | UTF-8 with `latin-1` fallback |
| HTML | `.html`, `.htm` | Strips `<script>`/`<style>` blocks and tags |
| Word (optional) | `.docx` | Requires `doc-intelligence[docx]` |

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
    default_embedding_model="text-embedding-3-small",
    default_llm_model="gpt-3.5-turbo",
    default_chunking_strategy="recursive",  # "recursive" (fast/deterministic) or "llm"
    default_chunk_size=2000,
    default_chunk_overlap=200,
    default_min_chunk_size=200,
    default_retrieval_limit=10,
    default_max_per_document=3,
    default_min_similarity_score=0.3,
    default_temperature=0.7,
    conversation_history_limit=10,
    embedding_batch_size=100,
    sql_echo=False,
)

di = DocIntelligence(config)
```

Supported environment variables when using `DocIntelligenceConfig.from_env()`:
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`
- `DATABASE_URL` (default: `sqlite+aiosqlite:///./rag_pipeline.db`)
- `DOC_INTEL_DB_SCHEMA`, `DOC_INTEL_AUTO_CREATE_TABLES`, `DOC_INTEL_ENGINE_OPTIONS` (JSON object)
- `DOC_INTEL_STORAGE_DIR` (default: `./data/uploads`)
- `DEFAULT_EMBEDDING_MODEL`, `DEFAULT_LLM_MODEL`, `DEFAULT_CHUNKING_STRATEGY`

You can also inject a custom `openai_client` (such as an `AsyncOpenAI` subclass or test double) via `AsyncDocIntelligence(config, openai_client=...)` or `DocIntelligence(config, openai_client=...)`.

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

### 3. Plug In a Custom Vector Database (`BaseVectorStore`)

Subclass `BaseVectorStore` and pass `vector_store=...` to integrate external vector databases (such as pgvector, Qdrant, or Chroma) while keeping KB, document, and conversation metadata in your SQL database:

```python
from doc_intelligence import AsyncDocIntelligence, BaseVectorStore

class MyVectorStore(BaseVectorStore):
    async def add_embeddings(self, session, knowledge_base_id, items): ...
    async def search(self, session, knowledge_base_id, query_embedding, limit=10, min_score=0.3, filters=None, max_per_document=None):
        # Return dicts with: chunk_id, text, chunk_index, document_id,
        # knowledge_base_id, document_filename, similarity_score, metadata
        ...
    async def delete_document(self, session, knowledge_base_id, document_id): ...
    async def delete_knowledge_base(self, session, knowledge_base_id): ...

di = AsyncDocIntelligence(vector_store=MyVectorStore())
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

---

## Optional Server & UI

This repository also ships an optional FastAPI REST service and Streamlit UI built on top of `doc_intelligence`:

- **FastAPI Server** (`pip install -e ".[server]"`):
  ```bash
  uvicorn app.main:app --host 0.0.0.0 --port 8000
  ```
  - Interactive OpenAPI docs are available at `http://localhost:8000/docs`.
  - Configure the backend database and storage using `DATABASE_URL`, `DOC_INTEL_DB_SCHEMA`, `DOC_INTEL_AUTO_CREATE_TABLES`, `DOC_INTEL_ENGINE_OPTIONS`, and `DOC_INTEL_STORAGE_DIR`.
  - Set `LOAD_SAMPLE_DATA=true` (optional `SAMPLE_KB_NAME`) to seed `./sample_data` into a knowledge base on startup.
  - Or run via Docker Compose (`docker compose up --build`), which persists SQLite/uploads under `./data`.
  - See [docs/api_docs.md](docs/api_docs.md), [docs/design.md](docs/design.md), and [docs/setup_guide.md](docs/setup_guide.md) for endpoint details.

- **Streamlit UI** (`pip install -e ".[ui]"`):
  ```bash
  streamlit run streamlit_app.py
  ```

---

## Development & Testing

```bash
pip install -e ".[all]"
pytest tests/
```

The test suite mocks OpenAI completions/embeddings deterministically and validates cross-dialect SQLAlchemy DDL offline, so tests run without requiring a live `OPENAI_API_KEY` or external database server.
