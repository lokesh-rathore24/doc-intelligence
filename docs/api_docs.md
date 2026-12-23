# Document Intelligence API Reference

Base prefix: `/api/v1`

### 1. Knowledge Bases

- `POST /api/v1/knowledge-bases` — Create a knowledge base
  ```bash
  curl -X POST "http://localhost:8000/api/v1/knowledge-bases" \
    -H "Content-Type: application/json" \
    -d '{"name": "Product Docs", "description": "User guides", "chunking_strategy": "recursive"}'
  ```
- `GET /api/v1/knowledge-bases` — List all knowledge bases with document counts
- `GET /api/v1/knowledge-bases/{kb_id}` — Get details of a knowledge base
- `PATCH /api/v1/knowledge-bases/{kb_id}` — Update name, description, `system_prompt`, or model/chunking settings
- `DELETE /api/v1/knowledge-bases/{kb_id}` — Delete a knowledge base and cascade-delete its documents, vectors, and conversations

### 2. Document Upload & Management

- `POST /api/v1/knowledge-bases/{kb_id}/documents` — Upload one or more files (`multipart/form-data`)
  ```bash
  curl -X POST "http://localhost:8000/api/v1/knowledge-bases/{kb_id}/documents" \
    -F "files=@./sample_data/00_Integration_Overview.md" \
    -F 'metadata={"team":"integrations"}'
  ```
  Query flags:
  - `async_process=true` queues extraction/embedding in FastAPI `BackgroundTasks` and returns `status="pending"` immediately.
  - `deduplicate=true` (default) skips re-indexing identical file bytes (SHA-256) in the same KB.
- `GET /api/v1/knowledge-bases/{kb_id}/documents` — List documents in a KB
- `GET /api/v1/documents/{document_id}` — Inspect document status (`pending`, `processing`, `ready`, `failed`) and `chunk_count`
- `DELETE /api/v1/knowledge-bases/{kb_id}/documents/{document_id}` — Remove a document, its chunks/embeddings, and its stored file

### 3. Semantic Search

- `POST /api/v1/knowledge-bases/{kb_id}/search`
  ```bash
  curl -X POST "http://localhost:8000/api/v1/knowledge-bases/{kb_id}/search" \
    -H "Content-Type: application/json" \
    -d '{
      "query": "How does OAuth token refresh work?",
      "limit": 5,
      "min_score": 0.3,
      "filters": {"file_type": "md"}
    }'
  ```

### 4. AI Chat & Conversations

- `POST /api/v1/knowledge-bases/{kb_id}/chat`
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
  Set `"stream": true` for `text/event-stream` Server-Sent Events (`ChatStreamChunk` payloads).
- `GET /api/v1/knowledge-bases/{kb_id}/conversations` — List conversations in a KB
- `GET /api/v1/conversations/{conversation_id}` — Get messages in a conversation
- `DELETE /api/v1/conversations/{conversation_id}` — Delete a conversation
