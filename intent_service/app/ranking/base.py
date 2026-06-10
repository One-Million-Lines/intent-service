"""Base ranker."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..domain.models import IntentMatch


class BaseRanker(ABC):
    @abstractmethod
    def rank(
        self,
        query: str,
        query_embedding: list[float],
        candidates: list[IntentMatch],
        top_k: int,
    ) -> list[IntentMatch]: ...
