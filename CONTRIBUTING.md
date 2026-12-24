# Contributing to `doc-intelligence`

Thank you for your interest in contributing!

## Development Setup

This repository standardizes local development, CI, and Docker builds on [`uv`](https://docs.astral.sh/uv/) and `uv.lock`.

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/lokesh-rathore24/doc-intelligence.git
   cd doc-intelligence
   ```

2. Sync the locked virtual environment with all optional extras (`server`, `ui`, `docx`, `dev`):
   ```bash
   uv sync --extra all
   ```
   *(If you modify dependencies in `pyproject.toml`, refresh the lockfile with `uv lock` and verify with `uv lock --check`.)*

3. Run the offline test suite (no external API keys required):
   ```bash
   uv run pytest tests/ -v
   ```

## Code Style & Checks

This repository configures `pre-commit` in [.pre-commit-config.yaml](.pre-commit-config.yaml) (`black`, `isort`, `flake8`, YAML checks, and whitespace checks).

```bash
uv run pre-commit install
uv run pre-commit run --all-files
```

## Areas Where Contributions Help

- **Custom Vector Store Implementations**: Examples and adapters for `BaseVectorStore` (`pgvector`, Qdrant, Chroma, Milvus).
- **Document Extractors**: Additional formats or improved parsing in `doc_intelligence/ingestion/extractors.py`.
- **Model Providers**: Additional `BaseModelProvider` implementations (Anthropic, Cohere, Bedrock, etc.).
- **Documentation & Examples**: Guides, benchmarks, and integration recipes under `examples/` and `docs/`.

## Pull Request Checklist

1. Add or update unit/integration tests in `tests/` covering new behavior (using offline fakes/mocks so CI passes without live API keys).
2. Update `uv.lock` (`uv lock`) if you added or changed dependencies in `pyproject.toml`.
3. Update relevant documentation in `README.md` or `docs/` if public APIs, schemas, or environment variables change.
4. Verify `uv lock --check` and `uv run pytest tests/` pass and `git diff` is focused on your change.
