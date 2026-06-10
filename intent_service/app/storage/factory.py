"""Build a vector store from settings."""
from __future__ import annotations

from ..core.config import Settings
from ..core.errors import ConfigError
from .base import BaseVectorStore
from .memory_store import MemoryVectorStore


def build_vector_store(settings: Settings, dimension: int) -> BaseVectorStore:
    name = settings.vector_store
    if name == "memory":
        return MemoryVectorStore()
    if name == "chroma":
        from .chroma_store import ChromaVectorStore

        return ChromaVectorStore(
            path=settings.chroma_path, collection_name=settings.collection_name
        )
    if name == "qdrant":
        from .qdrant_store import QdrantVectorStore

        return QdrantVectorStore(
            url=settings.qdrant_url,
            collection_name=settings.collection_name,
            api_key=settings.qdrant_api_key,
            dimension=dimension,
        )
    if name == "sqlite":
        from .sqlite_store import SqliteVecStore

        return SqliteVecStore(
            path=settings.sqlite_path,
            dimension=dimension,
            collection_name=settings.collection_name,
        )
    if name == "postgres":
        from .postgres_pgvector_store import PostgresPgvectorStore

        return PostgresPgvectorStore(
            dsn=settings.postgres_dsn,
            dimension=dimension,
            table=settings.postgres_table,
        )
    raise ConfigError(f"Unknown vector store: {name}")
