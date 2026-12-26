# Document Intelligence API Reference

Base prefix for resource endpoints: `/api/v1`  
Interactive Swagger/OpenAPI UI: `GET /docs`

**Authentication & Security Controls**:
- Set `DOC_INTEL_API_KEY` to enforce API key authentication on `/api/v1/*` routes via either `Authorization: Bearer <key>` or `X-API-Key: <key>` (`GET /` and `GET /health` remain unauthenticated).
- Set `DOC_INTEL_CORS_ORIGINS` (comma-separated origins, default `"*"`) and `DOC_INTEL_MAX_UPLOAD_BYTES` (default 50 MB) to control CORS and upload size limits.

### Health & Root

- `GET /` — Returns API welcome message, `version`, and `docs_url` (`/docs`)
- `GET /health` — Health check returning `{"status": "ok", "version": "<version>"}`

---

### 1. Knowledge Bases

- `POST /api/v1/knowledge-bases` — Create a knowledge base (supports `llm_provider`/`embedding_provider` such as `"openai"`, `"gemini"`, `"anthropic"`, or any registered custom provider name)
  ```bash
  curl -X POST "http://localhost:8000/api/v1/knowledge-bases" \
    -H "Content-Type: application/json" \
    -d '{
      "name": "Product Docs",
      "description": "User guides",
      "system_prompt": "Answer concisely and cite exact guides.",
      "llm_provider": "gemini",
      "embedding_provider": "gemini",
      "chunking_strategy": "recursive"
    }'
  ```
- `GET /api/v1/knowledge-bases` — List knowledge bases with `document_count` (supports optional `?limit=<n>&offset=<m>`)
- `GET /api/v1/knowledge-bases/{kb_id}` — Get details of a knowledge base
- `PATCH /api/v1/knowledge-bases/{kb_id}` — Update `name`, `description`, `system_prompt`, `llm_provider`, `llm_model`, `chunk_size`, `chunk_overlap`, `min_chunk_size`, `chunking_strategy`, or `metadata`
- `DELETE /api/v1/knowledge-bases/{kb_id}` — Delete a knowledge base and cascade-delete its documents, chunks, embeddings, stored files, and conversations

---

### 2. Document Upload & Management

- `POST /api/v1/knowledge-bases/{kb_id}/documents` — Upload one or more files (`multipart/form-data`)
  ```bash
  curl -X POST "http://localhost:8000/api/v1/knowledge-bases/{kb_id}/documents" \
    -F "files=@./sample_data/01_platform_overview.md" \
    -F 'metadata={"team":"platform"}' \
    -F "chunking_strategy=recursive"
  ```
  Form fields:
  - `files` (required, repeatable): Uploaded files (`.pdf`, `.md`, `.markdown`, `.txt`, `.csv`, `.json`, `.log`, `.rst`, `.yaml`, `.yml`, `.html`, `.htm`, `.docx`, `.png`, `.jpg`, `.jpeg`, `.webp`)
  - `metadata` (optional): JSON object string attached to chunk metadata
  - `chunking_strategy` (optional): Override `"recursive"` or `"llm"` for this upload
  Query parameters:
  - `async_process=true` (default `false`): Queues extraction/embedding in FastAPI `BackgroundTasks` and returns `status="pending"` immediately
  - `deduplicate=true` (default `true`): Skips re-indexing identical file bytes (SHA-256) already `ready` in the same KB (`deduplicated=true`)
  - `ocr_strategy` (optional): `"auto"`, `"never"`, `"ocr"`, or `"vision"`
  - `vision_extraction` (optional boolean): Force Vision-LLM page/image description fallback
  - `auto_enrich` (default `false`): Extract summary/document metadata automatically during ingestion
- `GET /api/v1/knowledge-bases/{kb_id}/documents` — List documents in a KB with `chunk_count` (supports `?limit=<n>&offset=<m>&status=<pending|processing|ready|failed>`)
- `GET /api/v1/knowledge-bases/{kb_id}/documents/{document_id}` — Get details of a document scoped to a KB
- `GET /api/v1/documents/{document_id}` — Inspect document status (`pending`, `processing`, `ready`, `failed`), `error_message`, and `chunk_count` (useful for polling async uploads)
- `POST /api/v1/knowledge-bases/{kb_id}/documents/{document_id}/reprocess` — Re-extract, re-chunk, and re-embed a stored document (`chunking_strategy`, `ocr_strategy`, `vision_extraction`, `auto_enrich`)
- `POST /api/v1/knowledge-bases/{kb_id}/documents/{document_id}/summarize` — Generate `DocumentSummaryResponse` (`summary`, `document_type`, `language`, `key_topics`) for a document
- `POST /api/v1/knowledge-bases/{kb_id}/retry-failed` — Reprocess all `failed` documents in a KB
- `POST /api/v1/knowledge-bases/{kb_id}/reindex` — Rebuild chunks and embeddings across stored documents in a KB
- `POST /api/v1/documents/extract` — Extract structured JSON matching a supplied `json_schema` from a stored `document_id` or raw `text`
- `DELETE /api/v1/knowledge-bases/{kb_id}/documents/{document_id}` — Remove a document, its chunks/embeddings, and its stored raw file

---

### 3. Semantic & Hybrid Search

- `POST /api/v1/knowledge-bases/{kb_id}/search` — Vector, keyword (BM25), or hybrid (RRF) search inside a KB
  ```bash
  curl -X POST "http://localhost:8000/api/v1/knowledge-bases/{kb_id}/search" \
    -H "Content-Type: application/json" \
    -d '{
      "query": "How does OAuth token refresh work?",
      "limit": 5,
      "min_score": 0.3,
      "max_per_document": 3,
      "search_mode": "hybrid",
      "rerank": false,
      "expand_neighbors": 0,
      "filters": {"file_type": {"$in": ["md", "pdf"]}}
    }'
  ```
  Supported `filters` keys: `document_id`, `document_ids`, `filename` / `document_filename`, `chunk_index`, or any custom chunk metadata key, with scalar equality, list membership, or operator dicts (`$in`, `$nin`, `$gte`, `$lte`, `$gt`, `$lt`, `$ne`, `$contains`).
- `POST /api/v1/search` — Convenience alias accepting `"knowledge_base_id"` in the JSON request body

---

### 4. AI Chat & Conversations

- `POST /api/v1/knowledge-bases/{kb_id}/chat` — Chat over a knowledge base (optionally passing `"agent_id"` to apply an Agent's prompt/settings within the KB)
  ```bash
  curl -X POST "http://localhost:8000/api/v1/knowledge-bases/{kb_id}/chat" \
    -H "Content-Type: application/json" \
    -d '{
      "messages": [{"role": "user", "content": "How does OAuth work?"}],
      "use_knowledge_base": true,
      "stream": false,
      "temperature": 0.7
    }'
  ```
  - Optional overrides: `conversation_id`, `agent_id`, `limit`, `min_score`, `max_per_document`, `filters`, `search_mode` (`"vector"` | `"keyword"` | `"hybrid"`), `rerank`, `expand_neighbors`, `rewrite_query`, `llm_provider`, `llm_model`, `max_tokens`, `temperature`
  - Response includes `sources` (with `page_number` and `section_path` when present), `usage`, and `latency_ms` breakdown.
  - **Streaming (`"stream": true`)**: Returns `text/event-stream` SSE events formatted as `data: <ChatStreamChunk JSON>\n\n`. Incremental chunks contain `delta`; the final chunk sets `done: true` with `sources`, `usage`, `latency_ms`, and `conversation_id`. Errors emit `event: error\ndata: {"error": "..."}\n\n`.
- `POST /api/v1/chat` — Convenience alias accepting `"knowledge_base_id"` and/or `"agent_id"` in the JSON request body (delegates to Agent chat if only `"agent_id"` is supplied)
- `GET /api/v1/knowledge-bases/{kb_id}/conversations` — List conversations in a KB (supports `?limit=<n>&offset=<m>`)
- `GET /api/v1/conversations/{conversation_id}` — Get full conversation history and message metadata (`sources`, `usage`, `provider`, `model`)
- `DELETE /api/v1/conversations/{conversation_id}` — Delete a conversation and its messages

---

### 5. Agents (System Prompt + Knowledge Base Scoping)

- `POST /api/v1/agents` — Create an agent with a `system_prompt` and optional `knowledge_base_id` / `knowledge_base_ids`
  ```bash
  curl -X POST "http://localhost:8000/api/v1/agents" \
    -H "Content-Type: application/json" \
    -d '{
      "name": "Support Agent",
      "system_prompt": "You are a helpful product specialist. Cite exact guides.",
      "knowledge_base_ids": ["<kb_id>"],
      "llm_provider": "gemini",
      "llm_model": "gemini-3.5-flash-lite",
      "temperature": 0.3,
      "use_knowledge_base": true,
      "retrieval_limit": 10,
      "min_similarity_score": 0.3,
      "max_per_document": 3
    }'
  ```
- `GET /api/v1/agents` — List agents (supports optional `?knowledge_base_id=<kb_id>` filter)
- `GET /api/v1/agents/{agent_id}` — Get agent details
- `PATCH /api/v1/agents/{agent_id}` — Update `name`, `description`, `system_prompt`, `llm_provider`, `llm_model`, `temperature`, `max_tokens`, `use_knowledge_base`, `retrieval_limit`, `min_similarity_score`, `max_per_document`, `default_filters`, `metadata`, or `knowledge_base_id`/`knowledge_base_ids`
- `DELETE /api/v1/agents/{agent_id}` — Delete an agent (existing conversations remain intact with `agent_id=null`)
- `PUT /api/v1/agents/{agent_id}/knowledge-bases/{kb_id}` — Attach a KB to an agent
- `DELETE /api/v1/agents/{agent_id}/knowledge-bases/{kb_id}` — Detach a KB from an agent
- `POST /api/v1/agents/{agent_id}/chat` — Chat with the agent across all attached KB(s) or scoped via optional `"knowledge_base_id"`; unset parameters inherit from the agent (`stream=true` emits SSE `ChatStreamChunk` payloads; set `"agentic": true` and optional `"max_agent_steps"` for iterative tool-calling search across KBs)
- `GET /api/v1/agents/{agent_id}/conversations` — List conversations belonging to an agent (supports `?limit=<n>&offset=<m>`)

---

### 6. HTTP Error Mapping

| Status Code | Exception | Typical Cause |
| --- | --- | --- |
| `400` | `ValidationError`, `ExtractionError`, `ValueError` | Invalid parameters, empty text, invalid JSON metadata, cross-KB/agent conversation mismatch, unreadable content, embedding dimension mismatch |
| `401` | API Key Middleware | Missing or invalid Bearer / `X-API-Key` header when `DOC_INTEL_API_KEY` is configured |
| `404` | `NotFoundError` | Knowledge base, agent, document, or conversation ID not found |
| `409` | `ConflictError` | Duplicate knowledge base or agent name |
| `413` | Upload Size Guard | Uploaded file exceeds `DOC_INTEL_MAX_UPLOAD_BYTES` |
| `415` | `UnsupportedFileError` | Unsupported file extension (or `.docx` uploaded without `python-docx` installed) |
| `502` | `ProviderError` | Upstream OpenAI, Gemini, or Anthropic API / network error |
| `503` | `ConfigurationError` | Missing provider API key or unconfigured provider |
| `500` | Unhandled Exception | Unexpected internal server error (returns a reference ID; stack trace stays in server logs) |
