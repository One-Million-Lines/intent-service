"""Provider/service interfaces.

Using `Protocol` for structural typing — third-party providers do not need
to inherit from these classes.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .models import EmbeddedIntentRecord, IntentMatch


@runtime_checkable
class EmbeddingProvider(Protocol):
    name: str

    def embed_text(self, text: str) -> list[float]: ...
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    @property
    def dimension(self) -> int: ...


@runtime_checkable
class VectorStore(Protocol):
    name: str

    def upsert(self, records: list[EmbeddedIntentRecord]) -> None: ...
    def search(
        self,
        embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[IntentMatch]: ...
    def delete(self, ids: list[str]) -> int: ...
    def list_ids(self) -> list[str]: ...
    def delete_collection(self) -> None: ...
    def health_check(self) -> bool: ...


@runtime_checkable
class Ranker(Protocol):
    def rank(
        self,
        query: str,
        query_embedding: list[float],
        candidates: list[IntentMatch],
        top_k: int,
    ) -> list[IntentMatch]: ...
