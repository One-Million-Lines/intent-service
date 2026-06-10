"""Passthrough ranker — the vector store already returns cosine-sorted results."""
from __future__ import annotations

from ..domain.models import IntentMatch
from .base import BaseRanker


class CosineRanker(BaseRanker):
    def rank(
        self,
        query: str,
        query_embedding: list[float],
        candidates: list[IntentMatch],
        top_k: int,
    ) -> list[IntentMatch]:
        # Vector stores already return sorted-by-score results; just enforce top_k.
        return candidates[:top_k]
