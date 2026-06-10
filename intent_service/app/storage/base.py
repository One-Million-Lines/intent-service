"""Base class for vector stores."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..domain.models import EmbeddedIntentRecord, IntentMatch


class BaseVectorStore(ABC):
    name: str = "base"

    @abstractmethod
    def upsert(self, records: list[EmbeddedIntentRecord]) -> None: ...

    @abstractmethod
    def search(
        self,
        embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[IntentMatch]: ...

    @abstractmethod
    def delete_collection(self) -> None: ...

    @abstractmethod
    def health_check(self) -> bool: ...
