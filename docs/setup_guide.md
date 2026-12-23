# Setup Guide

### Prerequisites

- Python 3.9 or higher
- OpenAI API key (required for embeddings, LLM chunking, and AI chat)

### Installation

1. **Install the package and extras:**
   ```bash
   pip install -e ".[all]"
   # or:
   pip install -r requirements.txt
   ```

2. **Configure environment variables (`.env` or shell):**
   ```bash
   OPENAI_API_KEY=your_openai_api_key_here
   DATABASE_URL=sqlite+aiosqlite:///./data/rag_pipeline.db
   DOC_INTEL_STORAGE_DIR=./data/uploads
   # Optional: seed ./sample_data on API startup
   LOAD_SAMPLE_DATA=false
   ```

3. **Run the FastAPI backend:**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   - Swagger UI: `http://localhost:8000/docs`
   - Health check: `http://localhost:8000/health`

4. **Run the Streamlit UI:**
   ```bash
   streamlit run streamlit_app.py
   ```

### Testing

```bash
pytest tests/
```
