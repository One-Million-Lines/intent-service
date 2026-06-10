"""Search service: text → embedding → vector store → rank."""
from __future__ import annotations

import logging
import time
from typing import Any

from ..core.logging import log_event
from ..domain.models import IntentMatch
from ..embeddings.base import BaseEmbeddingProvider
from ..ranking.base import BaseRanker
from ..storage.base import BaseVectorStore


logger = logging.getLogger(__name__)


class IntentSearchService:
    def __init__(
        self,
        embedder: BaseEmbeddingProvider,
        store: BaseVectorStore,
        ranker: BaseRanker,
        top_k_default: int = 5,
        top_k_max: int = 50,
        log_user_text: bool = False,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._ranker = ranker
        self._top_k_default = top_k_default
        self._top_k_max = top_k_max
        self._log_user_text = log_user_text

    def search(
        self,
        text: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[IntentMatch]:
        k = top_k or self._top_k_default
        k = max(1, min(k, self._top_k_max))
        # Default to active-only results. Callers can opt out by passing
        # filters={"status": "any"} or any concrete status value.
        effective_filters = dict(filters or {})
        status_filter = effective_filters.get("status")
        if status_filter is None:
            effective_filters["status"] = "active"
        elif status_filter == "any":
            effective_filters.pop("status")
        start = time.perf_counter()
        query_embedding = self._embedder.embed_text(text)
        candidates = self._store.search(
            query_embedding, top_k=k, filters=effective_filters or None
        )
        ranked = self._ranker.rank(text, query_embedding, candidates, k)
        duration_ms = int((time.perf_counter() - start) * 1000)
        fields: dict[str, Any] = {
            "top_k": k,
            "matches_count": len(ranked),
            "duration_ms": duration_ms,
        }
        if self._log_user_text:
            fields["text"] = text
        log_event(logger, "intent_search", **fields)
        return ranked
