"""Configuration settings for the Document Intelligence library."""

from __future__ import annotations

import os
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class DocIntelligenceConfig(BaseModel):
    """Configuration options for AsyncDocIntelligence and DocIntelligence."""

    database_url: str = Field(
        default="sqlite+aiosqlite:///./rag_pipeline.db",
        description="SQLAlchemy async database URL.",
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
    default_embedding_model: str = Field(
        default="text-embedding-3-small",
        description="Default embedding model for new knowledge bases.",
    )
    default_llm_model: str = Field(
        default="gpt-3.5-turbo",
        description="Default chat LLM model for new knowledge bases.",
    )
    default_chunking_strategy: Literal["recursive", "llm"] = Field(
        default="recursive",
        description="Default chunking strategy ('recursive' or 'llm').",
    )
    default_chunk_size: int = Field(default=2000, gt=0)
    default_chunk_overlap: int = Field(default=200, ge=0)
    default_min_chunk_size: int = Field(default=200, ge=0)
    default_retrieval_limit: int = Field(default=10, gt=0)
    default_max_per_document: Optional[int] = Field(default=3, ge=1)
    default_min_similarity_score: float = Field(default=0.3, ge=0.0, le=1.0)
    default_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    default_max_retries: int = Field(default=3, ge=1)
    conversation_history_limit: int = Field(default=10, ge=0)
    embedding_batch_size: int = Field(default=100, gt=0)
    text_preview_length: int = Field(default=200, gt=0)
    message_preview_length: int = Field(default=100, gt=0)
    sql_echo: bool = Field(default=False)

    @classmethod
    def from_env(cls, **overrides) -> "DocIntelligenceConfig":
        """Build configuration from environment variables with optional keyword overrides."""
        env_values = {
            "database_url": os.getenv(
                "DATABASE_URL", "sqlite+aiosqlite:///./rag_pipeline.db"
            ),
            "storage_dir": os.getenv("DOC_INTEL_STORAGE_DIR", "./data/uploads"),
            "openai_api_key": os.getenv("OPENAI_API_KEY"),
            "openai_base_url": os.getenv("OPENAI_BASE_URL"),
            "default_embedding_model": os.getenv(
                "DEFAULT_EMBEDDING_MODEL", "text-embedding-3-small"
            ),
            "default_llm_model": os.getenv("DEFAULT_LLM_MODEL", "gpt-3.5-turbo"),
            "default_chunking_strategy": os.getenv(
                "DEFAULT_CHUNKING_STRATEGY", "recursive"
            ),
        }
        # Strip None values from unset optional env vars unless explicitly overridden
        cleaned = {k: v for k, v in env_values.items() if v is not None}
        cleaned.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**cleaned)

    def resolve_api_key(self) -> Optional[str]:
        """Resolve API key from explicit config or environment."""
        return self.openai_api_key or os.getenv("OPENAI_API_KEY")
