# API Usage Examples

### 1. Chat Endpoint

Ask a question and get an answer with source citations:

```bash
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "What is the main agreement about?"}
    ],
    "temperature": 0.7
  }'
```

**Response:**
```json
{
  "message": {
    "role": "assistant",
    "content": "Based on the documents, the main agreement is..."
  },
  "conversation_id": "uuid-here",
  "sources": [
    {
      "document_id": "doc-id",
      "document_filename": "MSA_Docsum_Google.pdf",
      "chunk_id": "chunk-id",
      "chunk_index": 0,
      "similarity_score": 0.85,
      "text_preview": "The agreement covers..."
    }
  ],
  "usage": {
    "prompt_tokens": 500,
    "completion_tokens": 150,
    "total_tokens": 650
  }
}
```

### 2. Continue a Conversation

Use the `conversation_id` from the previous response:

```bash
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "What are the key terms?"}
    ],
    "conversation_id": "uuid-from-previous-response"
  }'
```

### 3. Get Conversation History

```bash
curl "http://localhost:8000/api/v1/conversations/{conversation_id}"
```

### 4. List Documents

```bash
curl "http://localhost:8000/api/v1/documents"
```

### 5. Get Document Details

```bash
curl "http://localhost:8000/api/v1/documents/{document_id}"
```

### 6. Vector Search (for testing)

```bash
curl -X POST "http://localhost:8000/api/v1/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the agreement about?",
    "limit": 5,
    "min_score": 0.5
  }'
```

## API Endpoints

### POST `/api/v1/chat`
Main chat endpoint for asking questions.

**Request Body:**
- `messages` (List[ChatMessage]): List of messages (at least one user message)
- `conversation_id` (Optional[str]): Continue existing conversation
- `use_knowledge_base` (bool, default: true): Whether to use RAG
- `temperature` (float, default: 0.7): Response temperature
- `max_tokens` (Optional[int]): Max tokens to generate

**Response:**
- `message`: Assistant response
- `conversation_id`: Conversation ID
- `sources`: List of source citations
- `usage`: Token usage information

### GET `/api/v1/conversations/{conversation_id}`
Get conversation history.

**Response:**
- `conversation_id`: Conversation ID
- `created_at`: Creation timestamp
- `updated_at`: Last update timestamp
- `messages`: List of messages

### GET `/api/v1/documents`
List all documents in the knowledge base.

**Response:**
- `total`: Number of documents
- `documents`: List of document objects

### GET `/api/v1/documents/{document_id}`
Get document details.

**Response:**
- Document metadata and chunk count

### POST `/api/v1/search`
Vector search endpoint (for testing/debugging).

**Request Body:**
- `query` (str): Search query
- `limit` (int, default: 5): Max results
- `min_score` (float, default: 0.0): Minimum similarity score
- `filters` (Optional[Dict]): Metadata filters

**Response:**
- `query`: Original query
- `results`: List of matching chunks
- `total_found`: Number of results
