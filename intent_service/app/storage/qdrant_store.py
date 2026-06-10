"""Qdrant vector store. Recommended for production-like deployments."""
from __future__ import annotations

from typing import Any

from ..core.errors import ConfigError, VectorStoreError
from ..domain.models import EmbeddedIntentRecord, IntentMatch
from .base import BaseVectorStore


class QdrantVectorStore(BaseVectorStore):
    name = "qdrant"

    def __init__(
        self,
        url: str,
        collection_name: str = "intents",
        api_key: str | None = None,
        dimension: int = 1536,
    ) -> None:
        try:
            from qdrant_client import QdrantClient  # type: ignore
            from qdrant_client.http import models as qmodels  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ConfigError(
                "qdrant-client not installed. Install with: pip install intent-service[qdrant]"
            ) from e
        self._qmodels = qmodels
        self._client = QdrantClient(url=url, api_key=api_key)
        self._collection_name = collection_name
        self._dimension = dimension
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        try:
            collections = {c.name for c in self._client.get_collections().collections}
            if self._collection_name not in collections:
                self._client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config=self._qmodels.VectorParams(
                        size=self._dimension, distance=self._qmodels.Distance.COSINE
                    ),
                )
        except Exception as e:  # pragma: no cover - needs a real server
            raise VectorStoreError(f"Qdrant ensure_collection failed: {e}") from e

    @staticmethod
    def _stable_int_id(s: str) -> int:
        # Qdrant point ids must be int or UUID; derive a stable 63-bit int from hex.
        import hashlib

        return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:15], 16)

    def upsert(self, records: list[EmbeddedIntentRecord]) -> None:
        if not records:
            return
        points = []
        for r in records:
            payload: dict[str, Any] = dict(r.metadata)
            payload["intent_id"] = r.id
            payload["intent_text"] = r.intent_text
            payload["group_intent"] = r.group_intent
            payload["action_name"] = r.action_name
            payload["status"] = r.status
            points.append(
                self._qmodels.PointStruct(
                    id=self._stable_int_id(r.id), vector=r.embedding, payload=payload
                )
            )
        try:
            self._client.upsert(collection_name=self._collection_name, points=points)
        except Exception as e:  # pragma: no cover
            raise VectorStoreError(f"Qdrant upsert failed: {e}") from e

    def search(
        self,
        embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[IntentMatch]:
        q_filter = None
        if filters:
            must = [
                self._qmodels.FieldCondition(
                    key=k, match=self._qmodels.MatchValue(value=v)
                )
                for k, v in filters.items()
            ]
            q_filter = self._qmodels.Filter(must=must)
        try:
            hits = self._client.search(
                collection_name=self._collection_name,
                query_vector=embedding,
                limit=top_k,
                query_filter=q_filter,
            )
        except Exception as e:  # pragma: no cover
            raise VectorStoreError(f"Qdrant search failed: {e}") from e

        matches: list[IntentMatch] = []
        for h in hits:
            payload = dict(h.payload or {})
            intent_id = str(payload.pop("intent_id", h.id))
            intent_text = str(payload.pop("intent_text", ""))
            group_intent = str(payload.pop("group_intent", ""))
            action_name = str(payload.pop("action_name", ""))
            status = str(payload.pop("status", "active"))
            # Qdrant returns cosine similarity in [-1, 1]; normalize to [0, 1].
            score = max(0.0, min(1.0, (float(h.score) + 1.0) / 2.0))
            matches.append(
                IntentMatch(
                    id=intent_id,
                    intent_text=intent_text,
                    group_intent=group_intent,
                    action_name=action_name,
                    score=round(score, 6),
                    status=status,
                    metadata=payload,
                )
            )
        return matches

    def delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        try:
            self._client.delete(
                collection_name=self._collection_name,
                points_selector=self._qmodels.PointIdsList(
                    points=[self._stable_int_id(i) for i in ids]
                ),
            )
        except Exception as e:  # pragma: no cover
            raise VectorStoreError(f"Qdrant delete failed: {e}") from e
        return len(ids)

    def list_ids(self) -> list[str]:
        ids: list[str] = []
        offset = None
        try:
            while True:
                points, next_offset = self._client.scroll(
                    collection_name=self._collection_name,
                    with_payload=["intent_id"],
                    with_vectors=False,
                    limit=1000,
                    offset=offset,
                )
                for p in points:
                    payload = p.payload or {}
                    ids.append(str(payload.get("intent_id", p.id)))
                if next_offset is None:
                    break
                offset = next_offset
        except Exception as e:  # pragma: no cover
            raise VectorStoreError(f"Qdrant list_ids failed: {e}") from e
        return ids

    def delete_collection(self) -> None:
        try:
            self._client.delete_collection(self._collection_name)
            self._ensure_collection()
        except Exception as e:  # pragma: no cover
            raise VectorStoreError(f"Qdrant delete_collection failed: {e}") from e

    def health_check(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception:
            return False
