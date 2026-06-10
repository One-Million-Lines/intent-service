from intent_service.app.embeddings.dummy_provider import DummyEmbeddingProvider
from intent_service.app.ingestion.csv_loader import CsvIntentLoader
from intent_service.app.ranking.cosine_ranker import CosineRanker
from intent_service.app.services.intent_ingestion_service import IntentIngestionService
from intent_service.app.services.intent_search_service import IntentSearchService
from intent_service.app.storage.memory_store import MemoryVectorStore


def _services():
    emb = DummyEmbeddingProvider(dimension=64)
    store = MemoryVectorStore()
    ingestion = IntentIngestionService(CsvIntentLoader(), emb, store, batch_size=2)
    search = IntentSearchService(emb, store, CosineRanker(), top_k_default=3, top_k_max=10)
    return ingestion, search, store


def test_ingest_and_search(tmp_csv):
    ingestion, search, store = _services()
    report = ingestion.ingest_csv(str(tmp_csv))
    assert report.status == "success"
    assert report.inserted == 3
    assert report.rows_invalid == 0
    matches = search.search("remind me tomorrow", top_k=2)
    assert matches
    assert matches[0].intent_text == "remind me tomorrow"


def test_search_top_k_caps():
    _, search, store = _services()
    # empty store still works
    matches = search.search("anything", top_k=999)
    assert len(matches) == 0


def test_replace_existing(tmp_csv):
    ingestion, _, store = _services()
    ingestion.ingest_csv(str(tmp_csv))
    assert len(store) == 3
    ingestion.ingest_csv(str(tmp_csv), replace_existing=True)
    assert len(store) == 3  # not doubled
