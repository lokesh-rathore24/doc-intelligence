# Use Python 3.11 slim image as base
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for PDF processing and healthchecks
RUN apt-get update && apt-get install -y \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE requirements.txt ./
COPY doc_intelligence/ ./doc_intelligence/
COPY app/ ./app/
COPY sample_data/ ./sample_data/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[server,docx]"

RUN mkdir -p /app/data/uploads
EXPOSE 8000
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
ENV DATABASE_URL=sqlite+aiosqlite:///./data/rag_pipeline.db
ENV DOC_INTEL_STORAGE_DIR=/app/data/uploads

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# Run the FastAPI application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
