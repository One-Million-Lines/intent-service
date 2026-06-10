"""Optional local embedding provider via sentence-transformers."""
from __future__ import annotations

from ..core.errors import ConfigError
from .base import BaseEmbeddingProvider


class SentenceTransformersEmbeddingProvider(BaseEmbeddingProvider):
    name = "sentence_transformers"

    def __init__(self, model: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ConfigError(
                "sentence-transformers not installed. "
                "Install with: pip install intent-service[sbert]"
            ) from e
        self._model = SentenceTransformer(model)
        self._dimension = int(self._model.get_sentence_embedding_dimension() or 0)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, v)) for v in vecs]
