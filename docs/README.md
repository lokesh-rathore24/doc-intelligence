# RAG Pipeline Documentation Guide

**TL;DR:**  
This RAG pipeline provides conversational AI over a document knowledge base, featuring the following architecture:

- **Database Schema:** Purpose-built to support efficient storage and retrieval for conversational AI tasks.
- **Embeddings:** Document chunks are embedded using the OpenAI Embedding API, ensuring high-quality vector representations.
- **Vector Storage:** Both document chunks and embeddings are stored in a SQLite database.
- **Embedding Format:** Embeddings are stored as BLOBs (pickled NumPy arrays) for fast similarity search and efficient storage.
- **Similarity Search:** NumPy is used to compute cosine similarity between vectors for semantic retrieval.
- **Conversation Management:** Full conversation history is persistently maintained in the database.


## 📖 Documentation Overview

# 🏗️ Architecture & Design
- **[design.md](design.md)** - Complete system architecture and technical design decisions
  - System components and data flow
  - RAG pipeline process (document ingestion, query processing, conversation management)
  - Database schema with detailed table descriptions
  - Technology choices and rationale (SQLite, NumPy-based vector search, OpenAI models)
  - Performance considerations and indexing strategy

# 🚀 Getting Started
- **[setup_guide.md](setup_guide.md)** - Step-by-step installation and setup instructions
  - Prerequisites and dependencies
  - Environment configuration (OpenAI API key setup)
  - Running the application
  - First-time startup process
  - Testing instructions

# 🔌 API Reference
- **[api_docs.md](api_docs.md)** - Complete API documentation with examples
  - All available endpoints with request/response formats
  - Interactive examples using cURL
  - Chat endpoint usage and conversation management
  - Document management and search endpoints
  - Token usage and response structure

## 📊 Visual Documentation

# Architecture Diagrams
- **[architecture_diagram.jpg](architecture_diagram.jpg)** - Visual system architecture overview
- **[architecture_diagram.txt](architecture_diagram.txt)** - Text-based architecture diagram
  - Complete data flow visualization
  - Service layer interactions
  - Database relationships
  - External API integrations

# Database Design
- **[erd_diagram.jpg](erd_diagram.jpg)** - Entity Relationship Diagram (visual)
- **[erd_diagram.txt](erd_diagram.txt)** - Detailed ERD with relationships
  - Complete database schema
  - Table relationships and constraints
  - Indexing strategy
  - Foreign key relationships and cascade rules


