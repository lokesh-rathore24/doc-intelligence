# Document Intelligence Library

A modular Python **Document Intelligence** library, FastAPI REST API, and Streamlit studio for creating isolated **knowledge bases**, uploading and indexing documents, and chatting over your knowledge with AI.

## Core Capabilities

- **Knowledge Base Management**: Create isolated knowledge bases with custom system prompts, LLM/embedding model choices, and chunking settings.
- **Multi-Format Document Upload**: Ingest PDF, Markdown, plain text, CSV, JSON, HTML, and optional DOCX files with content-hash deduplication and clean deletion.
- **KB-Scoped Semantic Search & AI Chat**: Vector similarity search (in-memory KB-partitioned NumPy index backed by SQLite/SQLAlchemy), metadata filtering, multi-turn conversation persistence, source citations, and streaming responses.
- **Three Ways to Use**:
  1. **Python Library (`doc_intelligence`)** — synchronous `DocIntelligence` and asynchronous `AsyncDocIntelligence` SDKs.
  2. **FastAPI REST API (`app/`)** — full HTTP endpoints including `multipart/form-data` uploads and SSE streaming.
  3. **Streamlit UI (`streamlit_app.py`)** — interactive web interface for managing KBs, uploading files, and chatting.

---

## Installation

Install the core library (or include `[server]`, `[ui]`, `[docx]`, or `[all]` extras):

```bash
# Core Python library only
pip install -e .

# Library + FastAPI server + Streamlit UI + test tools
pip install -e ".[all]"
# or:
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
export OPENAI_API_KEY=your_openai_api_key_here
```

---

## Quick Start: Python Library

```python
from doc_intelligence import DocIntelligence

with DocIntelligence(database_url="sqlite+aiosqlite:///./data/rag_pipeline.db") as di:
    kb = di.create_knowledge_base(
        "Product Documentation",
        description="Customer-facing product guides",
        system_prompt="Answer concisely using only the provided product docs.",
    )

    di.upload_document(kb.id, "./sample_data/00_Integration_Overview.md")
    di.upload_text(kb.id, "Enterprise SLA guarantees 99.9% uptime.", title="sla.txt")

    reply = di.chat(kb.id, "What uptime does the Enterprise SLA guarantee?")
    print(reply.message.content)
    for src in reply.sources:
        print(f" - {src.document_filename} (score={src.similarity_score:.2f})")
```

Async usage (`AsyncDocIntelligence`) and streaming (`chat_stream`) are also built in:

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

asyncio.run(main())
```

---

## Running the REST API & Streamlit UI

1. **Start the FastAPI server:**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   - OpenAPI docs: `http://localhost:8000/docs`
   - Health check: `http://localhost:8000/health`
   - Optional: set `LOAD_SAMPLE_DATA=true` to seed `./sample_data` into a sample knowledge base on startup.

2. **Start the Streamlit UI (in a second terminal):**
   ```bash
   streamlit run streamlit_app.py
   ```

---

## Testing

```bash
pytest tests/
```

The test suite mocks OpenAI completions and embeddings deterministically so all SDK, isolation, upload, and FastAPI endpoint tests run offline without requiring an API key.
