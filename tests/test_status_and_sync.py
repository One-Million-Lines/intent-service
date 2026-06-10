"""Tests for status column handling and directory sync."""
from __future__ import annotations

from pathlib import Path

import pytest

from intent_service.app.embeddings.dummy_provider import DummyEmbeddingProvider
from intent_service.app.ingestion.csv_loader import CsvIntentLoader
from intent_service.app.ranking.cosine_ranker import CosineRanker
from intent_service.app.services.intent_ingestion_service import IntentIngestionService
from intent_service.app.services.intent_search_service import IntentSearchService
from intent_service.app.storage.memory_store import MemoryVectorStore


def _wired():
    emb = DummyEmbeddingProvider(dimension=64)
    store = MemoryVectorStore()
    ingestion = IntentIngestionService(CsvIntentLoader(), emb, store, batch_size=4)
    search = IntentSearchService(emb, store, CosineRanker(), top_k_default=10, top_k_max=20)
    return ingestion, search, store


def test_default_status_active_when_column_missing(tmp_path: Path):
    p = tmp_path / "a.csv"
    p.write_text(
        "intent_text,group_intent,action_name\n" '"hi","g","a"\n',
        encoding="utf-8",
    )
    records, _ = CsvIntentLoader().load(p)
    assert records[0].status == "active"


def test_status_column_honored(tmp_path: Path):
    p = tmp_path / "a.csv"
    p.write_text(
        "intent_text,group_intent,action_name,status\n"
        '"on","g","a","active"\n'
        '"off","g","a","inactive"\n',
        encoding="utf-8",
    )
    records, errs = CsvIntentLoader().load(p)
    assert errs == []
    statuses = {r.intent_text: r.status for r in records}
    assert statuses == {"on": "active", "off": "inactive"}


def test_invalid_status_reported(tmp_path: Path):
    p = tmp_path / "a.csv"
    p.write_text(
        "intent_text,group_intent,action_name,status\n" '"hi","g","a","weird"\n',
        encoding="utf-8",
    )
    records, errs = CsvIntentLoader().load(p)
    assert records == []
    assert len(errs) == 1


def test_search_filters_inactive_by_default(tmp_path: Path):
    p = tmp_path / "a.csv"
    p.write_text(
        "intent_text,group_intent,action_name,status\n"
        '"current intent","g","a","active"\n'
        '"old intent","g","a","inactive"\n',
        encoding="utf-8",
    )
    ingestion, search, store = _wired()
    ingestion.ingest_csv(str(p))
    assert len(store) == 2
    matches = search.search("current intent")
    assert all(m.status == "active" for m in matches)
    assert all(m.intent_text != "old intent" for m in matches)


def test_search_status_any_includes_inactive(tmp_path: Path):
    p = tmp_path / "a.csv"
    p.write_text(
        "intent_text,group_intent,action_name,status\n"
        '"on","g","a","active"\n'
        '"off","g","a","inactive"\n',
        encoding="utf-8",
    )
    ingestion, search, _ = _wired()
    ingestion.ingest_csv(str(p))
    matches = search.search("anything", filters={"status": "any"})
    texts = {m.intent_text for m in matches}
    assert "on" in texts and "off" in texts


def test_sync_directory_deletes_orphans_and_inactive(tmp_path: Path):
    d = tmp_path / "csv"
    d.mkdir()
    f1 = d / "a.csv"
    f1.write_text(
        "intent_text,group_intent,action_name,status\n"
        '"keep me","g","a","active"\n'
        '"remove me","g","b","inactive"\n',
        encoding="utf-8",
    )
    f2 = d / "b.csv"
    f2.write_text(
        "intent_text,group_intent,action_name\n" '"also keep","g","c"\n',
        encoding="utf-8",
    )

    ingestion, search, store = _wired()
    # First sync seeds the store. The inactive "remove me" row is skipped (not
    # inserted), so nothing to delete yet.
    rep1 = ingestion.sync_directory(str(d))
    assert rep1.upserted == 2  # "keep me" + "also keep"
    assert rep1.deleted == 0
    ids_after_first = set(store.list_ids())
    assert len(ids_after_first) == 2

    # Flip "keep me" to inactive in the file — next sync must remove it.
    f1.write_text(
        "intent_text,group_intent,action_name,status\n"
        '"keep me","g","a","inactive"\n',
        encoding="utf-8",
    )
    rep2 = ingestion.sync_directory(str(d))
    assert rep2.deleted == 1  # the now-inactive "keep me"
    assert "also keep" in {r.intent_text for r in search.search("anything")}

    # Remove file b.csv -> "also keep" is now orphaned, must be deleted.
    f2.unlink()
    rep3 = ingestion.sync_directory(str(d))
    assert rep3.deleted == 1
    assert store.list_ids() == []


def test_sync_missing_directory_raises(tmp_path: Path):
    ingestion, _, _ = _wired()
    with pytest.raises(FileNotFoundError):
        ingestion.sync_directory(str(tmp_path / "nope"))
