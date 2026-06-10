"""Wiring: build & cache services from settings."""
from __future__ import annotations

from functools import lru_cache

from ..core.config import Settings, get_settings
from ..embeddings.factory import build_embedding_provider
from ..ingestion.csv_loader import CsvIntentLoader
from ..ranking.cosine_ranker import CosineRanker
from ..services.intent_ingestion_service import IntentIngestionService
from ..services.intent_search_service import IntentSearchService
from ..storage.factory import build_vector_store


class Container:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = build_embedding_provider(settings)
        self.store = build_vector_store(settings, dimension=self.embedder.dimension)
        self.ranker = CosineRanker()
        self.loader = CsvIntentLoader()
        self.ingestion = IntentIngestionService(
            loader=self.loader,
            embedder=self.embedder,
            store=self.store,
            batch_size=settings.embedding_batch_size,
        )
        self.search = IntentSearchService(
            embedder=self.embedder,
            store=self.store,
            ranker=self.ranker,
            top_k_default=settings.top_k_default,
            top_k_max=settings.top_k_max,
            log_user_text=settings.log_user_text,
        )


@lru_cache
def get_container() -> Container:
    return Container(get_settings())


def reset_container_cache() -> None:
    get_container.cache_clear()
