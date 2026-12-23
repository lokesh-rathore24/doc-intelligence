# Document Intelligence Architecture & Design

## Layered Architecture

1. **Core Library (`doc_intelligence/`)**: Framework-agnostic Python SDK (`AsyncDocIntelligence` and synchronous `DocIntelligence`) with explicit `Database` session lifecycle (no global request-middleware coupling).
2. **FastAPI REST Layer (`app/`)**: Thin HTTP wrapper exposing KB management, `multipart/form-data` uploads, background ingestion, SSE streaming chat, and search endpoints.
3. **Streamlit UI (`streamlit_app.py`)**: Interactive multi-KB workspace for creating KBs, uploading documents, and chatting with citations.

## Data Model

- **`knowledge_bases`**: Isolated namespaces storing custom `system_prompt`, `embedding_model`, `llm_model`, `chunk_size`, `chunk_overlap`, and `chunking_strategy` (`recursive` or `llm`).
- **`documents`**: Scoped by `knowledge_base_id` (`CASCADE`), storing `content_hash` (SHA-256) for per-KB deduplication, `content_type`, `file_size`, and ingestion `status` (`pending`, `processing`, `ready`, `failed`).
- **`chunks` & `embeddings`**: Chunks include `knowledge_base_id` and `document_id`; embeddings store pickled `float32` NumPy arrays in `BLOB`.
- **`conversations` & `messages`**: Conversations are bound to a `knowledge_base_id` so chat history never crosses KB boundaries.

## Ingestion & Vector Retrieval

- **Extractors (`doc_intelligence/ingestion/extractors.py`)**: Registry supporting `.pdf` (`pdfplumber` + `PyPDF2` fallback), `.md`/`.txt`/`.csv`/`.json`/`.log`, `.html`, and optional `.docx`.
- **Chunking (`doc_intelligence/ingestion/chunking.py`)**: Fast deterministic recursive splitter (default) or windowed OpenAI semantic chunker (`strategy="llm"`).
- **Batched Async Embeddings (`doc_intelligence/ingestion/embeddings.py`)**: Calls `AsyncOpenAI.embeddings.create` in batches with exponential backoff.
- **KB-Partitioned Vector Index (`doc_intelligence/db/vector_store.py`)**: Caches L2-normalized vectors per `knowledge_base_id` and executes vectorized NumPy cosine similarity with metadata filtering and `max_per_document` diversity capping.
