"""Centralised typed configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with validation and sensible local defaults."""

    app_name: str = "AI Job Discovery & Matching Platform"
    environment: Literal["local", "dev", "prod"] = "local"
    log_level: str = "INFO"

    # Storage
    sqlite_db_path: Path = Path("data/job_platform.db")
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection_name: str = "jobs_v1"

    # Gemini API
    gemini_api_key: str | None = None
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = Field(default=768, gt=0)
    gemini_chat_model: str = "gemini-3.5-flash-lite"

    # Retrieval & Reranking
    cross_encoder_model: str = "ms-marco-MiniLM-L-12-v2"
    retrieval_top_k: int = Field(default=30, gt=0)
    rerank_top_k: int = Field(default=10, gt=0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def require_gemini_api_key(self) -> str:
        """Return Gemini API key or raise an explicit error when missing."""
        if not self.gemini_api_key or not self.gemini_api_key.strip():
            raise ValueError(
                "GEMINI_API_KEY is not set. Add it to your .env file before running "
                "embedding or RAG operations."
            )
        return self.gemini_api_key.strip()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
