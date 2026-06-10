"""Chroma vector store. Persistent, file-backed."""
from __future__ import annotations

from typing import Any

from ..core.errors import ConfigError, VectorStoreError
from ..domain.models import EmbeddedIntentRecord, IntentMatch
from .base import BaseVectorStore


class ChromaVectorStore(BaseVectorStore):
    name = "chroma"

    def __init__(self, path: str, collection_name: str = "intents") -> None:
        try:
            import chromadb  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ConfigError(
                "chromadb not installed. Install with: pip install intent-service[chroma]"
            ) from e
        self._client = chromadb.PersistentClient(path=path)
        self._collection_name = collection_name
        self._collection = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, records: list[EmbeddedIntentRecord]) -> None:
        if not records:
            return
        ids = [r.id for r in records]
        embeddings = [r.embedding for r in records]
        documents = [r.intent_text for r in records]
        metadatas: list[dict[str, Any]] = []
        for r in records:
            md = dict(r.metadata)
            md["group_intent"] = r.group_intent
            md["action_name"] = r.action_name
            md["status"] = r.status
            metadatas.append(md)
        try:
            self._collection.upsert(
                ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
            )
        except Exception as e:
            raise VectorStoreError(f"Chroma upsert failed: {e}") from e

    def search(
        self,
        embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[IntentMatch]:
        try:
            where = filters or None
            res = self._collection.query(
                query_embeddings=[embedding], n_results=top_k, where=where
            )
        except Exception as e:
            raise VectorStoreError(f"Chroma query failed: {e}") from e

        matches: list[IntentMatch] = []
        ids = (res.get("ids") or [[]])[0]
        documents = (res.get("documents") or [[]])[0]
        metadatas = (res.get("metadatas") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        for i, _id in enumerate(ids):
            md = dict(metadatas[i] or {})
            group_intent = md.pop("group_intent", "")
            action_name = md.pop("action_name", "")
            status = md.pop("status", "active")
            # cosine distance in [0, 2] → similarity in [-1, 1] → normalized [0,1]
            distance = float(distances[i]) if i < len(distances) else 0.0
            sim = 1.0 - distance
            score = max(0.0, min(1.0, (sim + 1.0) / 2.0))
            matches.append(
                IntentMatch(
                    id=str(_id),
                    intent_text=str(documents[i]) if i < len(documents) else "",
                    group_intent=str(group_intent),
                    action_name=str(action_name),
                    score=round(score, 6),
                    status=str(status),
                    metadata=md,
                )
            )
        return matches

    def delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        try:
            self._collection.delete(ids=ids)
        except Exception as e:
            raise VectorStoreError(f"Chroma delete failed: {e}") from e
        return len(ids)

    def list_ids(self) -> list[str]:
        try:
            res = self._collection.get(include=[])
        except Exception as e:
            raise VectorStoreError(f"Chroma list_ids failed: {e}") from e
        return [str(i) for i in (res.get("ids") or [])]

    def delete_collection(self) -> None:
        try:
            self._client.delete_collection(self._collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name, metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            raise VectorStoreError(f"Chroma delete_collection failed: {e}") from e

    def health_check(self) -> bool:
        try:
            self._client.heartbeat()
            return True
        except Exception:
            return False
