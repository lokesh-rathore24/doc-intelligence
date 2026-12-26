# Setup Guide

### Prerequisites

- **Python 3.9+**
- API key for **OpenAI** (`OPENAI_API_KEY`) and/or **Google Gemini** (`GEMINI_API_KEY` or `GOOGLE_API_KEY`)

---

### Installation

This repository manages locked dependencies with [`uv`](https://docs.astral.sh/uv/) (`uv.lock`). For local development, server, and UI workflows, sync all optional extras defined in [pyproject.toml](../pyproject.toml):

```bash
# Recommended: sync core library + FastAPI server + Streamlit UI + DOCX + dev tools
uv sync --extra all

# Core library only
uv sync
```

Available optional extras (usable with `uv sync --extra <name>` or `pip install "doc-intelligence[<name>]"`):
- `doc-intelligence[docx]` — `.docx` extraction via `python-docx`
- `doc-intelligence[postgres]` — PostgreSQL async driver (`asyncpg`)
- `doc-intelligence[mysql]` — MySQL/MariaDB async driver (`aiomysql`)
- `doc-intelligence[server]` — FastAPI REST server (`fastapi`, `uvicorn`, `python-multipart`)
- `doc-intelligence[ui]` — Streamlit Studio UI (`streamlit`, `requests`)
- `doc-intelligence[dev]` — Test & tooling dependencies (`pytest`, `pytest-asyncio`, `httpx`, `pre-commit`)
- `doc-intelligence[all]` — Core + `server`, `ui`, `docx`, and `dev`

Alternatively, install via `pip` from [requirements.txt](../requirements.txt) (also used for Streamlit Community Cloud):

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
# DEFAULT_LLM_MODEL=gpt-3.5-turbo         # or e.g. gemini-3.5-flash-lite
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
   uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   - Swagger / OpenAPI UI: `http://localhost:8000/docs`
   - Health check: `http://localhost:8000/health`

2. **Run the Streamlit UI (in a separate terminal):**
   ```bash
   uv run streamlit run streamlit_app.py
   ```
   Point the sidebar **API Base URL** to your running FastAPI server (default `http://localhost:8000`), or run in single-process embedded mode (`DOC_INTEL_EMBEDDED_API=true uv run streamlit run streamlit_app.py`) / click **Start Built-in API Server** in the UI.

---

### Deploying on Streamlit Community Cloud

`streamlit_app.py` supports running both the Streamlit UI and the FastAPI backend inside a single Streamlit Community Cloud container:

1. Connect the repository in Streamlit Community Cloud with main file `streamlit_app.py` (Cloud installs dependencies from `requirements.txt`).
2. Add your configuration under **App Settings → Secrets**, for example:
   ```toml
   OPENAI_API_KEY = "sk-..."
   # GEMINI_API_KEY = "..."
   DOC_INTEL_EMBEDDED_API = "true"
   LOAD_SAMPLE_DATA = "true"
   ```
   `streamlit_app.py` automatically bridges `st.secrets` into environment variables before initializing `app.main:app` in a background thread (`127.0.0.1:8000`).
3. **Persistence note**: Streamlit Cloud's local disk is ephemeral. For persistent knowledge bases across app sleeps/redeploys, uncomment `asyncpg>=0.29.0` in `requirements.txt` and configure a managed PostgreSQL database in Secrets:
   ```toml
   DATABASE_URL = "postgresql+asyncpg://user:password@host:5432/dbname"
   DOC_INTEL_STORAGE_DIR = ""
   ```
   Alternatively, deploy FastAPI separately using `Dockerfile` (Render, Railway, Fly.io, Cloud Run) and set `DOC_INTEL_API_URL = "https://your-api-url"` in Secrets.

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
uv run pytest tests/ -v
```
