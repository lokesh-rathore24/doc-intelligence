# Document Intelligence API Reference

Base prefix for resource endpoints: `/api/v1`  
Interactive Swagger/OpenAPI UI: `GET /docs`

### Health & Root

- `GET /` — Returns API welcome message, `version`, and `docs_url` (`/docs`)
- `GET /health` — Health check returning `{"status": "ok", "version": "<version>"}`

---

### 1. Knowledge Bases

- `POST /api/v1/knowledge-bases` — Create a knowledge base (supports `llm_provider`/`embedding_provider`: `"openai"` or `"gemini"`)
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
- `GET /api/v1/knowledge-bases` — List all knowledge bases with `document_count`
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
  - `files` (required, repeatable): Uploaded files (`.pdf`, `.md`, `.markdown`, `.txt`, `.csv`, `.json`, `.log`, `.rst`, `.yaml`, `.yml`, `.html`, `.htm`, `.docx`)
  - `metadata` (optional): JSON object string attached to chunk metadata
  - `chunking_strategy` (optional): Override `"recursive"` or `"llm"` for this upload
  Query parameters:
  - `async_process=true` (default `false`): Queues extraction/embedding in FastAPI `BackgroundTasks` and returns `status="pending"` immediately
  - `deduplicate=true` (default `true`): Skips re-indexing identical file bytes (SHA-256) already `ready` in the same KB (`deduplicated=true`)
- `GET /api/v1/knowledge-bases/{kb_id}/documents` — List documents in a KB with `chunk_count`
- `GET /api/v1/knowledge-bases/{kb_id}/documents/{document_id}` — Get details of a document scoped to a KB
- `GET /api/v1/documents/{document_id}` — Inspect document status (`pending`, `processing`, `ready`, `failed`), `error_message`, and `chunk_count` (useful for polling async uploads)
- `DELETE /api/v1/knowledge-bases/{kb_id}/documents/{document_id}` — Remove a document, its chunks/embeddings, and its stored raw file

---

### 3. Semantic Search

- `POST /api/v1/knowledge-bases/{kb_id}/search` — Vector similarity search inside a KB
  ```bash
  curl -X POST "http://localhost:8000/api/v1/knowledge-bases/{kb_id}/search" \
    -H "Content-Type: application/json" \
    -d '{
      "query": "How does OAuth token refresh work?",
      "limit": 5,
      "min_score": 0.3,
      "max_per_document": 3,
      "filters": {"file_type": "md"}
    }'
  ```
  Supported `filters` keys: `document_id`, `document_ids`, `filename` / `document_filename`, or any custom chunk metadata key.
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
  - Optional overrides: `conversation_id`, `agent_id`, `limit`, `min_score`, `max_per_document`, `filters`, `llm_provider`, `llm_model`, `max_tokens`, `temperature`
  - **Streaming (`"stream": true`)**: Returns `text/event-stream` SSE events formatted as `data: <ChatStreamChunk JSON>\n\n`. Incremental chunks contain `delta`; the final chunk sets `done: true` with `sources`, `usage`, and `conversation_id`. Errors emit `event: error\ndata: {"error": "..."}\n\n`.
- `POST /api/v1/chat` — Convenience alias accepting `"knowledge_base_id"` and/or `"agent_id"` in the JSON request body (delegates to Agent chat if only `"agent_id"` is supplied)
- `GET /api/v1/knowledge-bases/{kb_id}/conversations` — List conversations in a KB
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
      "llm_model": "gemini-2.5-flash",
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
- `POST /api/v1/agents/{agent_id}/chat` — Chat with the agent across all attached KB(s) or scoped via optional `"knowledge_base_id"`; unset parameters inherit from the agent (`stream=true` emits SSE `ChatStreamChunk` payloads)
- `GET /api/v1/agents/{agent_id}/conversations` — List conversations belonging to an agent

---

### 6. HTTP Error Mapping

| Status Code | Exception | Typical Cause |
| --- | --- | --- |
| `400` | `ValidationError`, `ExtractionError`, `ValueError` | Invalid parameters, empty text, invalid JSON metadata, cross-KB/agent conversation mismatch, unreadable content |
| `404` | `NotFoundError` | Knowledge base, agent, document, or conversation ID not found |
| `409` | `ConflictError` | Duplicate knowledge base or agent name |
| `415` | `UnsupportedFileError` | Unsupported file extension (or `.docx` uploaded without `python-docx` installed) |
| `502` | `ProviderError` | Upstream OpenAI or Gemini API / network error |
| `503` | `ConfigurationError` | Missing `OPENAI_API_KEY` or `GEMINI_API_KEY`/`GOOGLE_API_KEY` |
| `500` | Unhandled Exception | Unexpected internal server error |
