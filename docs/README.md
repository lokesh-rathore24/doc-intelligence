# Document Intelligence Documentation Guide

**TL;DR:**  
`doc-intelligence` is a framework-agnostic Python library (with an optional FastAPI REST backend and Streamlit Studio UI) for creating isolated **Knowledge Bases**, configuring **AI Agents**, ingesting multi-format documents, and running grounded semantic search and streaming chat using **OpenAI** or **Google Gemini** over a portable SQLAlchemy database (SQLite, PostgreSQL, MySQL) and pluggable vector store (`BaseVectorStore`).

---

## Documentation Index

### Overview & SDK
- **[../README.md](../README.md)** — Project overview, Python SDK quickstart (`DocIntelligence` / `AsyncDocIntelligence`), configuration reference, BYO DB/vector store examples, and exceptions

### Architecture & Design
- **[design.md](design.md)** — Layered architecture, 8-table multi-KB & agent data model, multi-provider registry, BYO database/vector store design, ingestion pipeline, and RAG retrieval flow
- **[architecture_diagram.jpg](architecture_diagram.jpg)** — Visual system architecture diagram
- **[architecture_diagram.txt](architecture_diagram.txt)** — Text-based architecture diagram and request/ingestion data flows

### Database Schema
- **[erd_diagram.jpg](erd_diagram.jpg)** — Visual Entity Relationship Diagram (ERD)
- **[erd_diagram.txt](erd_diagram.txt)** — Detailed text ERD covering all 8 tables, foreign keys, cascade rules, and indexes

### Setup & API Reference
- **[setup_guide.md](setup_guide.md)** — Installation extras, environment variables, FastAPI/Streamlit/Docker Compose execution, and test commands
- **[api_docs.md](api_docs.md)** — Complete REST API and SSE streaming reference with cURL examples and HTTP error mappings
