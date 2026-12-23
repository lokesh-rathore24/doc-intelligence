# Setup Guide

### Prerequisites

- **Python 3.9+**
- API key for **OpenAI** (`OPENAI_API_KEY`) and/or **Google Gemini** (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)

---

### Installation

Install the package and optional extras defined in [pyproject.toml](../pyproject.toml):

```bash
# Core library only
pip install -e .

# Recommended: library + FastAPI server + Streamlit UI + DOCX + dev tools
pip install -e ".[all]"
```

Available optional extras:
- `doc-intelligence[docx]` — `.docx` extraction via `python-docx`
- `doc-intelligence[postgres]` — PostgreSQL async driver (`asyncpg`)
- `doc-intelligence[mysql]` — MySQL/MariaDB async driver (`aiomysql`)
- `doc-intelligence[server]` — FastAPI REST server (`fastapi`, `uvicorn`, `python-multipart`)
- `doc-intelligence[ui]` — Streamlit Studio UI (`streamlit`, `requests`)
- `doc-intelligence[dev]` — Test & tooling dependencies (`pytest`, `pytest-asyncio`, `httpx`, `pre-commit`)
- `doc-intelligence[all]` — Core + `server`, `ui`, `docx`, and `dev`

Alternatively, install pinned server/UI/dev dependencies directly via:

```bash
pip install -r requirements.txt
```

---

### Environment Configuration

Copy [.env.example](../.env.example) to `.env` (or export variables in your shell):

```bash
cp .env.example .env
```

Available settings:

```bash
# Provider Credentials
OPENAI_API_KEY=your_openai_api_key_here
# OPENAI_BASE_URL=https://api.openai.com/v1
GEMINI_API_KEY=your_gemini_api_key_here
# GOOGLE_API_KEY=your_gemini_api_key_here
# GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta

# Default Providers & Models
DEFAULT_LLM_PROVIDER=openai               # "openai" or "gemini"
DEFAULT_EMBEDDING_PROVIDER=openai         # "openai" or "gemini"
# DEFAULT_LLM_MODEL=gpt-3.5-turbo         # or e.g. gemini-2.5-flash
# DEFAULT_EMBEDDING_MODEL=text-embedding-3-small  # or e.g. gemini-embedding-001
DEFAULT_CHUNKING_STRATEGY=recursive       # "recursive" or "llm"

# Database & File Storage
DATABASE_URL=sqlite+aiosqlite:///./data/rag_pipeline.db
# DOC_INTEL_DB_SCHEMA=knowledge           # Optional schema (PostgreSQL / MySQL)
# DOC_INTEL_AUTO_CREATE_TABLES=true       # Set false when managing migrations externally
# DOC_INTEL_ENGINE_OPTIONS={"pool_size": 10}
DOC_INTEL_STORAGE_DIR=./data/uploads
DOC_INTEL_VECTOR_CACHE_MAX_KBS=64         # Max KBs cached in RAM ("none" for unlimited)

# Logging
LOG_LEVEL=INFO                            # DEBUG, INFO, WARNING, ERROR
LOG_FORMAT=text                           # "text" or "json"

# Optional Startup Seeding (FastAPI app.main)
LOAD_SAMPLE_DATA=false                    # Set true to ingest ./sample_data on startup
# SAMPLE_KB_NAME=Sample Knowledge Base
```

> **Database Note:** Sync-style URLs (`postgresql://...`, `postgres://...`, `mysql://...`, `sqlite:///...`) are normalized automatically to async drivers (`postgresql+asyncpg://`, `mysql+aiomysql://`, `sqlite+aiosqlite://`). Ensure the matching driver extra (`[postgres]` or `[mysql]`) is installed when using external databases.

---

### Running Locally

1. **Run the FastAPI backend:**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   - Swagger / OpenAPI UI: `http://localhost:8000/docs`
   - Health check: `http://localhost:8000/health`

2. **Run the Streamlit UI (in a separate terminal):**
   ```bash
   streamlit run streamlit_app.py
   ```
   Point the sidebar **API Base URL** to your running FastAPI server (default `http://localhost:8000`).

---

### Running with Docker Compose

Build and start the API container (persists SQLite/uploads under `./data:/app/data`):

```bash
docker compose up --build
```

The container exposes port `8000`, runs a `/health` check, and forwards provider keys, provider/model/chunking defaults, database/storage options, logging settings, and `LOAD_SAMPLE_DATA` / `SAMPLE_KB_NAME` from your environment or `.env`.

---

### Testing

Run the test suite (uses mocked OpenAI/Gemini transports and offline SQLAlchemy DDL checks):

```bash
pytest tests/
```
