"""Gemma embedding provider.

Two backends, selected via constructor arg:

1. `sentence_transformers` (default): loads a HuggingFace model locally.
   The default model is `google/embeddinggemma-300m`, Google's multilingual
   open-weights embedding model (~300M params, 768 dims). Other compatible
   HF models can be used (e.g. paraphrase-multilingual-MiniLM-L12-v2 for
   smaller, no-auth multilingual).

2. `google_genai`: calls the Google Generative AI API. Requires the
   `google-genai` package and `GOOGLE_API_KEY`. Model defaults to
   `gemini-embedding-001` (multilingual, 768/1536/3072 dims).

The provider is multilingual.
"""
from __future__ import annotations

from ..core.errors import ConfigError, EmbeddingProviderError
from .base import BaseEmbeddingProvider


class GemmaEmbeddingProvider(BaseEmbeddingProvider):
    name = "gemma"

    def __init__(
        self,
        backend: str = "sentence_transformers",
        model: str = "google/embeddinggemma-300m",
        api_key: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self._backend = backend
        self._model_name = model
        self._batch_size = batch_size
        if backend == "sentence_transformers":
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except ImportError as e:  # pragma: no cover
                raise ConfigError(
                    "sentence-transformers not installed. "
                    "Install with: pip install intent-service[gemma]"
                ) from e
            try:
                self._st_model = SentenceTransformer(model)
            except Exception as e:  # pragma: no cover
                raise ConfigError(
                    f"Failed to load Gemma model '{model}'. For gated models, "
                    f"authenticate first with `huggingface-cli login`. Error: {e}"
                ) from e
            self._dimension = int(self._st_model.get_sentence_embedding_dimension() or 0)
            self._client = None
        elif backend == "google_genai":
            if not api_key:
                raise ConfigError("GOOGLE_API_KEY is required for the google_genai backend.")
            try:
                from google import genai  # type: ignore
            except ImportError as e:  # pragma: no cover
                raise ConfigError(
                    "google-genai not installed. Install with: pip install intent-service[gemma]"
                ) from e
            self._client = genai.Client(api_key=api_key)
            self._st_model = None
            # Probe dimension with a tiny call so we know it upfront.
            try:
                resp = self._client.models.embed_content(model=model, contents="ping")
                self._dimension = len(resp.embeddings[0].values)
            except Exception as e:  # pragma: no cover
                raise EmbeddingProviderError(f"Google GenAI probe failed: {e}") from e
        else:
            raise ConfigError(f"Unknown Gemma backend: {backend}")

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._backend == "sentence_transformers":
            vecs = self._st_model.encode(  # type: ignore[union-attr]
                texts, normalize_embeddings=True, batch_size=self._batch_size
            )
            return [list(map(float, v)) for v in vecs]
        # google_genai
        try:
            resp = self._client.models.embed_content(  # type: ignore[union-attr]
                model=self._model_name, contents=texts
            )
            return [list(map(float, e.values)) for e in resp.embeddings]
        except Exception as e:  # pragma: no cover
            raise EmbeddingProviderError(f"Google GenAI embed failed: {e}") from e
