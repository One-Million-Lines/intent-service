"""Centralized configuration loaded from environment variables (.env supported)."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


EmbeddingProviderName = Literal["dummy", "openai", "sentence_transformers", "gemma"]
VectorStoreName = Literal["memory", "chroma", "qdrant", "sqlite", "postgres"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = "development"
    api_host: str = "0.0.0.0"
    api_port: int = 8000  # honored by `intent-service serve` and the Docker image

    # ---- Embedding provider ----
    embedding_provider: EmbeddingProviderName = "dummy"
    embedding_model: str = "text-embedding-3-small"
    embedding_batch_size: int = 100
    openai_api_key: str | None = None

    # Gemma
    gemma_backend: Literal["sentence_transformers", "google_genai"] = "sentence_transformers"
    gemma_model: str = "google/embeddinggemma-300m"
    google_api_key: str | None = None

    # ---- Vector store ----
    vector_store: VectorStoreName = "memory"
    vector_dimension: int = 128
    collection_name: str = "intents"

    top_k_default: int = 5
    top_k_max: int = 50

    # Chroma
    chroma_path: str = "./data/chroma"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None

    # SQLite
    sqlite_path: str = "./data/intents.sqlite"

    # Postgres
    postgres_dsn: str = "postgresql://intent:intent@localhost:5432/intent"
    postgres_table: str = "intent_embeddings"

    # ---- Logging ----
    log_level: str = "INFO"
    log_user_text: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
