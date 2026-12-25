# Use Python 3.11 slim image as base
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /uvx /bin/

WORKDIR /app

# Install system dependencies for PDF processing and healthchecks
RUN apt-get update && apt-get install -y \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project --extra server --extra docx

COPY doc_intelligence/ ./doc_intelligence/
COPY app/ ./app/
COPY sample_data/ ./sample_data/
RUN uv sync --frozen --no-dev --no-editable --extra server --extra docx

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/uploads \
    && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
ENV DATABASE_URL=sqlite+aiosqlite:///./data/rag_pipeline.db
ENV DOC_INTEL_STORAGE_DIR=/app/data/uploads

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# Run the FastAPI application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
