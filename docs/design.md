# RAG Pipeline Implementation Documentation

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
   - **PDF Text Extraction**: Use `pdfplumber` (primary) with `PyPDF2` fallback for robust text extraction
   - **Chunking Service**: Use `ChunkingService` to split the text into chunks
      - *Text Normalization*: 
        - Clean whitespace
        - Preserve paragraph structure
        - Normalize line breaks
      - *Intelligent Chunking*: Split into fixed size chunks with overlap
        - Preserve sentence boundaries using regex pattern `[.!?]+\s+`
        - Maintain paragraph structure with double newlines
        - Handle oversized paragraphs by sentence-level splitting
        - Merge small chunks (< 100 chars) with adjacent chunks when possible
   - **Embedding Generation**: using OpenAI Embedding API
   - **Persistent Storage**: Store documents, chunks, and embeddings in SQLite with proper indexing
   - **Duplicate Prevention**: Skip already processed documents based on 
   filename matching
   - **Caching**: Cache the embeddings in memory for fast retrieval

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
- Lightweight and requires no separate server
- Sufficient for this challenge's requirements
- Easy to set up and deploy

### Vector Storage: NumPy-based In-Memory Search

**Why NumPy instead of specialized vector DB?**
- No external dependencies required
- Simple and fast for this use case
- Cosine similarity computation is straightforward
- Embeddings are cached in memory for fast retrieval

**Implementation Details:**
- Embeddings stored as BLOB (pickled numpy arrays) in SQLite
- On startup, all embeddings loaded into memory cache
- Cosine similarity: `dot(a,b) / (norm(a) * norm(b))`
- Results sorted by similarity score (descending)

### Chunking Strategy

**Parameters:**
- Chunk size: Fixed size chunks with overlap
- Overlap: Fixed overlap between chunks

### Embedding Model: text-embedding-3-small

### LLM Model: gpt-3.5-turbo

**Why this model?**
- Cost-effective for chat completions
- Good quality for RAG tasks
- Fast response times
- Can be easily switched to gpt-4 for better quality

## Database Schema

### Tables

1. **documents**
   - `id` (String, PK): UUID-based unique document identifier
   - `filename` (String, NOT NULL, INDEXED): Original PDF filename for duplicate detection
   - `file_path` (String, NOT NULL): Absolute path to source PDF file
   - `uploaded_at` (DateTime, NOT NULL): UTC timestamp with automatic default
   - `meta_data` (JSON, NULLABLE): Extensible metadata storage
   - **Relationships**: One-to-many with chunks (CASCADE DELETE)

2. **chunks**
   - `id` (String, PK): UUID-based unique chunk identifier
   - `document_id` (String, FK, NOT NULL, INDEXED): Reference to parent document
   - `text` (Text, NOT NULL): Full chunk text content (up to ~1000 chars)
   - `chunk_index` (Integer, NOT NULL): Sequential order within document (0-based)
   - `meta_data` (JSON, NULLABLE): Chunk metadata (size, word count, source info)
   - `created_at` (DateTime, NOT NULL): UTC timestamp with automatic default
   - **Relationships**: Many-to-one with document, one-to-one with embedding
   - **Constraints**: CASCADE DELETE on document removal

3. **embeddings**
   - `id` (String, PK): UUID-based unique embedding identifier
   - `chunk_id` (String, FK, NOT NULL, UNIQUE, INDEXED): One-to-one chunk reference
   - `embedding_vector` (BLOB, NOT NULL): Serialized NumPy array (1536 dimensions)
   - `model_name` (String, NOT NULL): Embedding model identifier (e.g., "text-embedding-3-small")
   - `created_at` (DateTime, NOT NULL): UTC timestamp with automatic default
   - **Relationships**: One-to-one with chunk
   - **Constraints**: CASCADE DELETE on chunk removal, unique chunk mapping

4. **conversations**
   - `id` (String, PK): UUID-based unique conversation identifier
   - `created_at` (DateTime, NOT NULL): Conversation start timestamp
   - `updated_at` (DateTime, NOT NULL): Auto-updated on message additions
   - `meta_data` (JSON, NULLABLE): Session metadata (user info, settings)
   - **Relationships**: One-to-many with messages (CASCADE DELETE)

5. **messages**
   - `id` (String, PK): UUID-based unique message identifier
   - `conversation_id` (String, FK, NOT NULL, INDEXED): Parent conversation reference
   - `role` (String, NOT NULL): Message role ('user', 'assistant', 'system')
   - `content` (Text, NOT NULL): Full message content
   - `created_at` (DateTime, NOT NULL): Message timestamp for ordering
   - `meta_data` (JSON, NULLABLE): Message metadata (tokens, sources, etc.)
   - **Relationships**: Many-to-one with conversation
   - **Constraints**: CASCADE DELETE on conversation removal

### Database Indexes & Performance

**Primary Indexes:**
- `documents.filename` (B-Tree): Fast duplicate detection during ingestion
- `chunks.document_id` (B-Tree): Efficient document chunk retrieval
- `embeddings.chunk_id` (B-Tree + Unique): One-to-one chunk-embedding mapping
- `messages.conversation_id` (B-Tree): Conversation message lookup





