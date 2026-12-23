"""Configuration management loaded from environment variables and .env."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class Settings(BaseSettings):
    """Typed application settings for the RAG pipeline."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Groq LLM settings
    groq_api_key: str = Field(default="", description="Groq API key")
    groq_model: str = Field(
        default="openai/gpt-oss-20b",
        description="Groq chat model ID (e.g. openai/gpt-oss-20b, openai/gpt-oss-120b)",
    )
    groq_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    groq_max_tokens: int = Field(default=1024, gt=0)

    # Hugging Face embedding settings
    embedding_backend: Literal["local", "api"] = Field(
        default="local",
        description="Use local sentence-transformers or Hugging Face Inference API",
    )
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="Hugging Face embedding model ID",
    )
    hf_token: str = Field(
        default="",
        description="Optional HF token (required for gated models or API backend)",
    )
    embedding_batch_size: int = Field(default=32, gt=0)

    # Ingestion & chunking settings
    documents_dir: Path = Field(default=Path("data/documents"))
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    # Vector store settings (PostgreSQL + pgvector)
    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/rag_db",
        description="PostgreSQL connection string with pgvector extension available",
    )
    pgvector_table: str = Field(
        default="rag_chunks",
        description="PostgreSQL table name used to store chunk embeddings",
    )
    collection_name: str = Field(default="rag_documents", min_length=1)
    embedding_dim: int | None = Field(
        default=None,
        description="Optional fixed embedding dimension (auto-detected on first ingest if unset)",
    )

    # Retrieval settings
    top_k: int = Field(default=4, gt=0)
    score_threshold: float = Field(default=0.25, ge=0.0, le=1.0)

    # Logging
    log_level: str = Field(default="INFO")

    @field_validator("embedding_dim", mode="before")
    @classmethod
    def parse_optional_dim(cls, value: object) -> int | None:
        if value is None or value == "":
            return None
        dim = int(str(value))
        if dim <= 0:
            raise ValueError("embedding_dim must be a positive integer.")
        return dim

    @field_validator("pgvector_table")
    @classmethod
    def validate_table_name(cls, value: str) -> str:
        name = value.strip()
        if not _IDENTIFIER_RE.match(name):
            raise ValueError(
                f"Invalid pgvector_table '{value}'. Use letters, digits, and underscores only."
            )
        return name

    @model_validator(mode="after")
    def validate_and_resolve_paths(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})."
            )
        if not self.documents_dir.is_absolute():
            self.documents_dir = (BASE_DIR / self.documents_dir).resolve()
        return self

    def require_groq_api_key(self) -> str:
        key = self.groq_api_key.strip()
        if not key or key == "your_groq_api_key_here":
            raise ValueError(
                "GROQ_API_KEY is not configured. Copy .env.example to "
                ".env and set your Groq API key from https://console.groq.com/keys."
            )
        return key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
