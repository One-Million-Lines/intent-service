"""Build an embedding provider from settings."""
from __future__ import annotations

from ..core.config import Settings
from ..core.errors import ConfigError
from .base import BaseEmbeddingProvider
from .dummy_provider import DummyEmbeddingProvider


def build_embedding_provider(settings: Settings) -> BaseEmbeddingProvider:
    name = settings.embedding_provider
    if name == "dummy":
        return DummyEmbeddingProvider(dimension=settings.vector_dimension)
    if name == "openai":
        # OpenAI text-embedding-3-* models are multilingual.
        from .openai_provider import OpenAIEmbeddingProvider

        return OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key, model=settings.embedding_model
        )
    if name == "sentence_transformers":
        from .sentence_transformers_provider import SentenceTransformersEmbeddingProvider

        return SentenceTransformersEmbeddingProvider(model=settings.embedding_model)
    if name == "gemma":
        # Google's multilingual embedding family.
        from .gemma_provider import GemmaEmbeddingProvider

        return GemmaEmbeddingProvider(
            backend=settings.gemma_backend,
            model=settings.gemma_model,
            api_key=settings.google_api_key,
            batch_size=settings.embedding_batch_size,
        )
    raise ConfigError(f"Unknown embedding provider: {name}")
