"""Deterministic fake embeddings — for tests and demos. No network."""
from __future__ import annotations

import hashlib
import math

from .base import BaseEmbeddingProvider


class DummyEmbeddingProvider(BaseEmbeddingProvider):
    name = "dummy"

    def __init__(self, dimension: int = 128) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_text(self, text: str) -> list[float]:
        # derive bytes from hash, expand to dimension floats in [-1, 1]
        seed = hashlib.sha256(text.encode("utf-8")).digest()
        vec: list[float] = []
        i = 0
        while len(vec) < self._dimension:
            b = seed[i % len(seed)]
            # spread with a simple deterministic transform
            v = (b / 255.0) * 2.0 - 1.0
            vec.append(v)
            i += 1
        # normalize so cosine similarity is meaningful
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_text(t) for t in texts]
