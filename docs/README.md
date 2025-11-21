# RAG Pipeline Implementation Documentation

## Overview

This document describes the implementation of a Retrieval-Augmented Generation (RAG) pipeline built from scratch without using frameworks like LangChain or LlamaIndex. The system processes PDF documents, stores them in a SQLite database with vector embeddings, and provides a RESTful API for conversational AI interactions.

## Architecture

### System Components

The RAG pipeline consists of the following main components:

1. **API Layer** (`app/api/`): FastAPI endpoints for chat, document management, and search
2. **Service Layer** (`app/services/`): Business logic for embeddings, chunking, storage, and RAG
3. **Database Layer** (`app/db/`): SQLAlchemy models, database connection, and vector storage
4. **Main Application** (`app/main.py`): FastAPI app with startup document processing

### Data Flow

```
User Query → API Endpoint → RAG Service
                                    ↓
                    Embedding Service (generate query embedding)
                                    ↓
                    Vector Store (similarity search)
                                    ↓
                    Storage Service (retrieve chunks)
                                    ↓
                    RAG Service (build prompt with context)
                                    ↓
                    OpenAI API (generate response)
                                    ↓
                    Storage Service (save conversation)
                                    ↓
                    API Response (with sources)
```

### RAG Pipeline Process

1. **Document Ingestion** (on startup):
   - Extract text from PDF files in `sample_data/`
   - Split text into chunks (1000 chars, 200 char overlap)
   - Generate embeddings using OpenAI `text-embedding-3-small`
   - Store documents, chunks, and embeddings in SQLite

2. **Query Processing**:
   - User sends query via `/api/v1/chat` endpoint
   - Generate embedding for the query
   - Perform cosine similarity search to find top-k relevant chunks
   - Retrieve chunk text and metadata
   - Build prompt with context and conversation history
   - Call OpenAI Chat API (gpt-3.5-turbo) to generate response
   - Return response with source citations

3. **Conversation Management**:
   - Each conversation has a unique ID
   - Messages are stored in the database
   - Last 10 messages are included in context for continuity

## Design Decisions

### Database: SQLite

**Why SQLite?**
- Lightweight and requires no separate server
- Sufficient for this challenge's requirements
- Easy to set up and deploy
- Good performance for small to medium datasets
- Can be easily migrated to PostgreSQL/Supabase if needed

### Vector Storage: NumPy-based In-Memory Search

**Why NumPy instead of specialized vector DB?**
- No external dependencies required
- Simple and fast for this use case
- Cosine similarity computation is straightforward
- Embeddings are cached in memory for fast retrieval
- Can be easily replaced with a vector DB (e.g., Chroma, Qdrant) if needed

**Implementation Details:**
- Embeddings stored as BLOB (pickled numpy arrays) in SQLite
- On startup, all embeddings loaded into memory cache
- Cosine similarity: `dot(a,b) / (norm(a) * norm(b))`
- Results sorted by similarity score (descending)

### Chunking Strategy

**Parameters:**
- Chunk size: 1000 characters
- Overlap: 200 characters

**Approach:**
- Split by sentences to preserve context
- Maintain overlap between chunks to avoid losing context at boundaries
- Hard split if chunk still exceeds size limit after sentence splitting

### Embedding Model: text-embedding-3-small

**Why this model?**
- Good balance of quality and cost
- Fast inference
- 1536-dimensional vectors
- OpenAI's recommended model for most use cases

### LLM Model: gpt-3.5-turbo

**Why this model?**
- Cost-effective for chat completions
- Good quality for RAG tasks
- Fast response times
- Can be easily switched to gpt-4 for better quality

## Database Schema

### Tables

1. **documents**
   - `id` (String, PK): Unique document identifier
   - `filename` (String): Original filename
   - `file_path` (String): Path to source file
   - `uploaded_at` (DateTime): Timestamp
   - `metadata` (JSON): Additional metadata

2. **chunks**
   - `id` (String, PK): Unique chunk identifier
   - `document_id` (String, FK): Reference to document
   - `text` (Text): Chunk text content
   - `chunk_index` (Integer): Order within document
   - `metadata` (JSON): Chunk metadata
   - `created_at` (DateTime): Timestamp

3. **embeddings**
   - `id` (String, PK): Unique embedding identifier
   - `chunk_id` (String, FK, Unique): Reference to chunk
   - `embedding_vector` (BLOB): Serialized embedding vector
   - `model_name` (String): Embedding model used
   - `created_at` (DateTime): Timestamp

4. **conversations**
   - `id` (String, PK): Unique conversation identifier
   - `created_at` (DateTime): Creation timestamp
   - `updated_at` (DateTime): Last update timestamp
   - `metadata` (JSON): Additional metadata

5. **messages**
   - `id` (String, PK): Unique message identifier
   - `conversation_id` (String, FK): Reference to conversation
   - `role` (String): 'user', 'assistant', or 'system'
   - `content` (Text): Message content
   - `created_at` (DateTime): Timestamp
   - `metadata` (JSON): Additional metadata

### Indexes

- `documents.filename`: For quick document lookup
- `chunks.document_id`: For fetching document chunks
- `chunks.document_id, chunk_index`: Composite index for ordered retrieval
- `embeddings.chunk_id`: For embedding lookup
- `messages.conversation_id`: For conversation messages
- `messages.conversation_id, created_at`: Composite index for ordered messages

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- OpenAI API key

### Installation

1. **Clone the repository** (if not already done)

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set environment variables:**
   Create a `.env` file in the project root:
   ```bash
   OPENAI_API_KEY=your_openai_api_key_here
   ```
   
   Or export it:
   ```bash
   export OPENAI_API_KEY=your_openai_api_key_here
   ```

4. **Run the application:**
   ```bash
   python -m app.main
   ```
   
   Or using uvicorn directly:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

5. **Access the API:**
   - API Documentation: http://localhost:8000/docs
   - Health Check: http://localhost:8000/health

### First Run

On first startup, the application will:
1. Initialize the SQLite database (`rag_pipeline.db`)
2. Process all PDF files in the `sample_data/` folder
3. Extract text, chunk, generate embeddings, and store in database
4. This may take a few minutes depending on the number and size of PDFs

Subsequent runs will skip already processed documents.

## API Usage Examples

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

## Error Handling

The API includes comprehensive error handling:

- **400 Bad Request**: Invalid input (missing fields, validation errors)
- **404 Not Found**: Resource not found (document, conversation)
- **500 Internal Server Error**: Server-side errors (logged for debugging)

All errors include descriptive messages. API errors are logged with full stack traces for debugging.

## Logging

The application uses Python's logging module with INFO level by default. Logs include:
- Document processing status
- API request/response information
- Error details with stack traces
- Performance metrics (embedding generation, search times)

## Testing

Run tests with:
```bash
pytest tests/
```

## Performance Considerations

1. **Embedding Cache**: All embeddings are loaded into memory on startup for fast similarity search
2. **Batch Processing**: Embeddings can be generated in batches (though currently done sequentially)
3. **Conversation History**: Limited to last 10 messages to manage context window
4. **Chunk Size**: Optimized for balance between context and retrieval accuracy

## Future Improvements

Potential enhancements:
1. **Hybrid Search**: Combine vector search with keyword/BM25 search
2. **Re-ranking**: Use a cross-encoder to re-rank retrieved chunks
3. **Database Optimization**: Add more indexes, connection pooling
4. **Caching**: Cache frequent queries
5. **Streaming**: Support streaming responses for better UX
6. **Multi-modal**: Support images and other document types
7. **MCP Server**: Implement Model Context Protocol server for LLM integration

## Troubleshooting

### Documents not processing
- Check that PDF files exist in `sample_data/` folder
- Verify OpenAI API key is set correctly
- Check logs for error messages

### Slow performance
- First run processes all documents (may take time)
- Embedding generation depends on OpenAI API rate limits
- Consider reducing chunk size or number of documents

### API errors
- Verify OpenAI API key is valid
- Check API rate limits
- Review logs for detailed error messages

## License


