"""Configuration settings for the Document Intelligence library."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

from doc_intelligence.exceptions import ConfigurationError
from doc_intelligence.providers.registry import (
    DEFAULT_EMBEDDING_MODELS,
    DEFAULT_LLM_MODELS,
    infer_provider_from_model,
)

if os.getenv("DOC_INTEL_DISABLE_DOTENV", "").lower() not in ("1", "true", "yes"):
    load_dotenv()


def _parse_bool(value: Optional[str], default: bool) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _env_str(name: str) -> Optional[str]:
    raw = os.getenv(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


class DocIntelligenceConfig(BaseModel):
    """Configuration options for AsyncDocIntelligence and DocIntelligence."""

    database_url: str = Field(
        default="sqlite+aiosqlite:///./rag_pipeline.db",
        description=(
            "SQLAlchemy database URL (e.g. sqlite+aiosqlite:///..., "
            "postgresql+asyncpg://..., postgresql://..., mysql+aiomysql://...)."
        ),
    )
    database_schema: Optional[str] = Field(
        default=None,
        description="Optional database schema name (e.g. for PostgreSQL multi-schema setups).",
    )
    database_engine_options: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Extra keyword arguments forwarded to SQLAlchemy create_async_engine "
            "(e.g. pool_size, max_overflow, pool_pre_ping, pool_recycle, connect_args)."
        ),
    )
    auto_create_tables: bool = Field(
        default=True,
        description="Automatically create tables on initialize(). Set False when managing migrations externally.",
    )
    storage_dir: Optional[str] = Field(
        default="./data/uploads",
        description="Directory to store uploaded raw files; set None to disable raw file persistence.",
    )
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI API key (falls back to OPENAI_API_KEY env var when making LLM/embedding calls).",
    )
    openai_base_url: Optional[str] = Field(
        default=None,
        description="Optional custom OpenAI-compatible base URL.",
    )
    gemini_api_key: Optional[str] = Field(
        default=None,
        description="Google Gemini API key (falls back to GEMINI_API_KEY or GOOGLE_API_KEY env var).",
    )
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta",
        description="Google Gemini API base URL.",
    )
    anthropic_api_key: Optional[str] = Field(
        default=None,
        description="Anthropic API key (falls back to ANTHROPIC_API_KEY env var).",
    )
    anthropic_base_url: str = Field(
        default="https://api.anthropic.com/v1",
        description="Anthropic API base URL.",
    )
    default_embedding_provider: str = Field(
        default="openai",
        description="Default embedding provider (e.g. 'openai', 'gemini', or custom registered provider).",
    )
    default_llm_provider: str = Field(
        default="openai",
        description="Default chat/chunking LLM provider (e.g. 'openai', 'gemini', 'anthropic', or custom).",
    )
    default_embedding_model: Optional[str] = Field(
        default="text-embedding-3-small",
        description="Default embedding model for new knowledge bases.",
    )
    default_llm_model: Optional[str] = Field(
        default="gpt-4o-mini",
        description="Default chat LLM model for new knowledge bases.",
    )
    default_chunking_strategy: Literal["recursive", "llm"] = Field(
        default="recursive",
        description="Default chunking strategy ('recursive' or 'llm').",
    )
    default_chunk_size_unit: Literal["chars", "tokens"] = Field(
        default="chars",
        description="Unit for chunk_size and chunk_overlap ('chars' or 'tokens').",
    )
    default_ocr_strategy: Literal["none", "auto", "always"] = Field(
        default="none",
        description="OCR extraction strategy for PDFs/images ('none', 'auto', or 'always').",
    )
    default_vision_extraction: bool = Field(
        default=False,
        description="Use Vision-capable LLM provider as fallback for image/scanned PDF pages.",
    )
    default_chunk_size: int = Field(default=2000, gt=0)
    default_chunk_overlap: int = Field(default=200, ge=0)
    default_min_chunk_size: int = Field(default=200, ge=0)
    default_retrieval_limit: int = Field(default=10, gt=0)
    default_max_per_document: Optional[int] = Field(default=3, ge=1)
    default_min_similarity_score: float = Field(default=0.3, ge=0.0, le=1.0)
    default_search_mode: Literal["vector", "keyword", "hybrid"] = Field(
        default="hybrid",
        description="Default retrieval mode ('vector', 'keyword', or 'hybrid').",
    )
    default_rewrite_query: bool = Field(
        default=False,
        description="Rewrite follow-up chat queries into standalone search queries using conversation history.",
    )
    max_context_tokens: Optional[int] = Field(
        default=12000,
        gt=0,
        description="Maximum token budget for assembled LLM prompt (system + history + RAG context).",
    )
    default_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    default_max_retries: int = Field(default=3, ge=1)
    conversation_history_limit: int = Field(default=10, ge=0)
    embedding_batch_size: int = Field(default=100, gt=0)
    vector_cache_max_kbs: Optional[int] = Field(
        default=64,
        ge=1,
        description=(
            "Maximum number of Knowledge Base vector matrices retained in the "
            "in-memory LRU cache (set None to disable eviction)."
        ),
    )
    allow_legacy_pickle_vectors: bool = Field(
        default=False,
        description=(
            "Allow deserializing legacy pickle-encoded vector blobs on read. "
            "Keep False in production and migrate existing DBs with migrate_legacy_vectors()."
        ),
    )
    max_upload_bytes: Optional[int] = Field(
        default=50 * 1024 * 1024,
        gt=0,
        description="Maximum HTTP upload payload size in bytes per file (set None to disable limit).",
    )
    text_preview_length: int = Field(default=200, gt=0)
    message_preview_length: int = Field(default=100, gt=0)
    log_level: str = Field(default="INFO", description="Default log level (DEBUG, INFO, WARNING, ERROR).")
    log_format: Literal["text", "json"] = Field(
        default="text", description="Log output format ('text' or 'json')."
    )
    sql_echo: bool = Field(default=False)

    @field_validator("default_embedding_provider", "default_llm_provider")
    @classmethod
    def _normalize_provider_name(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not cleaned:
            raise ValueError("Provider name cannot be empty")
        return cleaned

    @model_validator(mode="after")
    def _align_provider_default_models(self) -> "DocIntelligenceConfig":
        if self.default_embedding_provider == "anthropic":
            raise ConfigurationError(
                "Anthropic does not provide an embeddings API; default_embedding_provider must be 'openai', 'gemini', or a custom embedding provider"
            )
        if self.default_chunk_overlap >= self.default_chunk_size:
            raise ValueError("default_chunk_overlap must be less than default_chunk_size")

        if "default_llm_model" not in self.model_fields_set:
            if self.default_llm_provider in DEFAULT_LLM_MODELS:
                self.default_llm_model = DEFAULT_LLM_MODELS[self.default_llm_provider]
            else:
                self.default_llm_model = None
        if "default_embedding_model" not in self.model_fields_set:
            if self.default_embedding_provider in DEFAULT_EMBEDDING_MODELS:
                self.default_embedding_model = DEFAULT_EMBEDDING_MODELS[
                    self.default_embedding_provider
                ]
            else:
                self.default_embedding_model = None
        return self

    @classmethod
    def from_env(cls, **overrides) -> "DocIntelligenceConfig":
        """Build configuration from environment variables with optional keyword overrides."""
        raw_engine_opts = _env_str("DOC_INTEL_ENGINE_OPTIONS")
        parsed_engine_opts: Optional[Dict[str, Any]] = None
        if raw_engine_opts:
            try:
                loaded = json.loads(raw_engine_opts)
            except json.JSONDecodeError as exc:
                raise ConfigurationError(
                    f"DOC_INTEL_ENGINE_OPTIONS must be valid JSON: {exc}"
                ) from exc
            if not isinstance(loaded, dict):
                raise ConfigurationError(
                    "DOC_INTEL_ENGINE_OPTIONS must be a JSON object"
                )
            parsed_engine_opts = loaded

        env_llm_model = _env_str("DEFAULT_LLM_MODEL")
        env_emb_model = _env_str("DEFAULT_EMBEDDING_MODEL")
        env_llm_provider = _env_str("DEFAULT_LLM_PROVIDER") or infer_provider_from_model(
            env_llm_model
        )
        env_emb_provider = _env_str(
            "DEFAULT_EMBEDDING_PROVIDER"
        ) or infer_provider_from_model(env_emb_model)

        env_log_fmt = _env_str("LOG_FORMAT")
        env_values: Dict[str, Any] = {
            "database_url": _env_str("DATABASE_URL")
            or "sqlite+aiosqlite:///./rag_pipeline.db",
            "database_schema": _env_str("DOC_INTEL_DB_SCHEMA"),
            "database_engine_options": parsed_engine_opts,
            "auto_create_tables": _parse_bool(
                os.getenv("DOC_INTEL_AUTO_CREATE_TABLES"), True
            ),
            "openai_api_key": _env_str("OPENAI_API_KEY"),
            "openai_base_url": _env_str("OPENAI_BASE_URL"),
            "gemini_api_key": _env_str("GEMINI_API_KEY") or _env_str("GOOGLE_API_KEY"),
            "gemini_base_url": _env_str("GEMINI_BASE_URL"),
            "anthropic_api_key": _env_str("ANTHROPIC_API_KEY"),
            "anthropic_base_url": _env_str("ANTHROPIC_BASE_URL"),
            "default_embedding_provider": env_emb_provider,
            "default_llm_provider": env_llm_provider,
            "default_embedding_model": env_emb_model,
            "default_llm_model": env_llm_model,
            "default_chunking_strategy": _env_str("DEFAULT_CHUNKING_STRATEGY")
            or "recursive",
            "log_level": _env_str("LOG_LEVEL") or "INFO",
            "log_format": env_log_fmt.lower() if env_log_fmt else "text",
            "allow_legacy_pickle_vectors": _parse_bool(
                os.getenv("DOC_INTEL_ALLOW_LEGACY_PICKLE_VECTORS"), False
            ),
        }
        cleaned = {k: v for k, v in env_values.items() if v is not None}

        raw_storage = os.getenv("DOC_INTEL_STORAGE_DIR")
        if raw_storage is not None:
            stripped_storage = raw_storage.strip()
            if stripped_storage.lower() in ("none", "null", ""):
                cleaned["storage_dir"] = None
            else:
                cleaned["storage_dir"] = stripped_storage

        raw_max_upload = os.getenv("DOC_INTEL_MAX_UPLOAD_BYTES")
        if raw_max_upload is not None:
            stripped_up = raw_max_upload.strip().lower()
            if stripped_up in ("none", "null", "unlimited", "0", ""):
                cleaned["max_upload_bytes"] = None
            else:
                try:
                    parsed_up = int(stripped_up)
                except ValueError as exc:
                    raise ConfigurationError(
                        "DOC_INTEL_MAX_UPLOAD_BYTES must be a positive integer or 'none'"
                    ) from exc
                if parsed_up < 1:
                    raise ConfigurationError(
                        "DOC_INTEL_MAX_UPLOAD_BYTES must be >= 1 or 'none'"
                    )
                cleaned["max_upload_bytes"] = parsed_up

        raw_cache_max = os.getenv("DOC_INTEL_VECTOR_CACHE_MAX_KBS")
        if raw_cache_max is not None:
            stripped = raw_cache_max.strip().lower()
            if stripped in ("none", "null", "unlimited", "0", ""):
                cleaned["vector_cache_max_kbs"] = None
            else:
                try:
                    parsed_max = int(stripped)
                except ValueError as exc:
                    raise ConfigurationError(
                        "DOC_INTEL_VECTOR_CACHE_MAX_KBS must be a positive integer or 'none'"
                    ) from exc
                if parsed_max < 1:
                    raise ConfigurationError(
                        "DOC_INTEL_VECTOR_CACHE_MAX_KBS must be >= 1 or 'none'"
                    )
                cleaned["vector_cache_max_kbs"] = parsed_max

        cleaned.update(overrides)
        return cls(**cleaned)

    def resolve_api_key(self) -> Optional[str]:
        """Resolve OpenAI API key from explicit config or environment."""
        return self.openai_api_key or os.getenv("OPENAI_API_KEY")

    def resolve_gemini_api_key(self) -> Optional[str]:
        """Resolve Gemini API key from explicit config or environment."""
        return (
            self.gemini_api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
        )

    def resolve_anthropic_api_key(self) -> Optional[str]:
        """Resolve Anthropic API key from explicit config or environment."""
        return self.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")

    @classmethod
    def for_ollama(
        cls,
        *,
        llm_model: str = "llama3.2",
        embedding_model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434/v1",
        database_url: str = "sqlite+aiosqlite:///./rag_pipeline.db",
        **overrides,
    ) -> "DocIntelligenceConfig":
        """Build a zero-API-key configuration targeting a local Ollama server."""
        params: Dict[str, Any] = {
            "database_url": database_url,
            "openai_api_key": "ollama",
            "openai_base_url": base_url,
            "default_llm_provider": "openai",
            "default_llm_model": llm_model,
            "default_embedding_provider": "openai",
            "default_embedding_model": embedding_model,
        }
        params.update(overrides)
        return cls(**params)
