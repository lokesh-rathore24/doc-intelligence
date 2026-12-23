# Contributing to `doc-intelligence`

Thank you for your interest in contributing!

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/lokesh-rathore24/doc-intelligence.git
   cd doc-intelligence
   ```

2. Create a virtual environment and install all optional dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e ".[all]"
   ```

3. Run the offline test suite (no external API keys required):
   ```bash
   pytest tests/ -v
   ```

## Code Style & Checks

This repository configures `pre-commit` in [.pre-commit-config.yaml](.pre-commit-config.yaml) (`black`, `isort`, `flake8`, YAML checks, and whitespace checks).

```bash
pre-commit install
pre-commit run --all-files
```

## Areas Where Contributions Help

- **Custom Vector Store Implementations**: Examples and adapters for `BaseVectorStore` (`pgvector`, Qdrant, Chroma, Milvus).
- **Document Extractors**: Additional formats or improved parsing in `doc_intelligence/ingestion/extractors.py`.
- **Model Providers**: Additional `BaseModelProvider` implementations (Anthropic, Cohere, Bedrock, etc.).
- **Documentation & Examples**: Guides, benchmarks, and integration recipes under `examples/` and `docs/`.

## Pull Request Checklist

1. Add or update unit/integration tests in `tests/` covering new behavior (using offline fakes/mocks so CI passes without live API keys).
2. Update relevant documentation in `README.md` or `docs/` if public APIs, schemas, or environment variables change.
3. Verify `pytest tests/` passes and `git diff` is focused on your change.
