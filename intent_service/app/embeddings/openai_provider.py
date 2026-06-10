"""OpenAI embedding provider. Requires the optional `openai` extra."""
from __future__ import annotations

from ..core.errors import ConfigError, EmbeddingProviderError
from .base import BaseEmbeddingProvider


# Approximate dimensions for known OpenAI embedding models.
_MODEL_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    name = "openai"

    def __init__(self, api_key: str | None, model: str = "text-embedding-3-small") -> None:
        if not api_key:
            raise ConfigError("OPENAI_API_KEY is required for the OpenAI embedding provider.")
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ConfigError(
                "openai package not installed. Install with: pip install intent-service[openai]"
            ) from e
        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._dimension = _MODEL_DIMENSIONS.get(model, 1536)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            resp = self._client.embeddings.create(model=self._model, input=texts)
        except Exception as e:  # pragma: no cover - depends on network
            raise EmbeddingProviderError(f"OpenAI embedding call failed: {e}") from e
        return [item.embedding for item in resp.data]
