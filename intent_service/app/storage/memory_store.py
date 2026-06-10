"""In-memory vector store. Great for tests and small demos."""
from __future__ import annotations

import math
from typing import Any

from ..domain.models import EmbeddedIntentRecord, IntentMatch
from .base import BaseVectorStore


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _match_filters(metadata: dict[str, Any], record_fields: dict[str, Any],
                   filters: dict[str, Any]) -> bool:
    for key, value in filters.items():
        # filters can match top-level record fields (group_intent, action_name) or metadata
        candidate = record_fields.get(key, metadata.get(key))
        if candidate != value:
            return False
    return True


class MemoryVectorStore(BaseVectorStore):
    name = "memory"

    def __init__(self) -> None:
        self._records: dict[str, EmbeddedIntentRecord] = {}

    def upsert(self, records: list[EmbeddedIntentRecord]) -> None:
        for r in records:
            self._records[r.id] = r

    def search(
        self,
        embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[IntentMatch]:
        results: list[tuple[float, EmbeddedIntentRecord]] = []
        for rec in self._records.values():
            if filters:
                fields = {
                    "group_intent": rec.group_intent,
                    "action_name": rec.action_name,
                    "intent_text": rec.intent_text,
                    "status": rec.status,
                }
                if not _match_filters(rec.metadata, fields, filters):
                    continue
            sim = _cosine_similarity(embedding, rec.embedding)
            # normalize to [0, 1] (cosine is in [-1, 1])
            score = (sim + 1.0) / 2.0
            results.append((score, rec))
        results.sort(key=lambda x: x[0], reverse=True)
        top = results[:top_k]
        return [
            IntentMatch(
                id=r.id,
                intent_text=r.intent_text,
                group_intent=r.group_intent,
                action_name=r.action_name,
                score=round(score, 6),
                status=r.status,
                metadata=r.metadata,
            )
            for score, r in top
        ]

    def delete(self, ids: list[str]) -> int:
        n = 0
        for _id in ids:
            if self._records.pop(_id, None) is not None:
                n += 1
        return n

    def list_ids(self) -> list[str]:
        return list(self._records.keys())

    def delete_collection(self) -> None:
        self._records.clear()

    def health_check(self) -> bool:
        return True

    # convenience for tests
    def __len__(self) -> int:
        return len(self._records)
