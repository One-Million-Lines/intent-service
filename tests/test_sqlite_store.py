"""SQLite vector store tests (requires sqlite-vec; installed via dev extra)."""
from __future__ import annotations

import pytest

pytest.importorskip("sqlite_vec")

from intent_service.app.domain.models import EmbeddedIntentRecord
from intent_service.app.embeddings.dummy_provider import DummyEmbeddingProvider
from intent_service.app.storage.sqlite_store import SqliteVecStore


def _records(emb):
    return [
        EmbeddedIntentRecord(
            id="a",
            intent_text="remind me to call John",
            group_intent="reminders",
            action_name="create_reminder",
            status="active",
            metadata={"language": "en"},
            embedding=emb.embed_text("remind me to call John"),
        ),
        EmbeddedIntentRecord(
            id="b",
            intent_text="draft reply",
            group_intent="email",
            action_name="draft_reply",
            status="active",
            metadata={"language": "en"},
            embedding=emb.embed_text("draft reply"),
        ),
        EmbeddedIntentRecord(
            id="c",
            intent_text="old intent",
            group_intent="legacy",
            action_name="x",
            status="inactive",
            metadata={},
            embedding=emb.embed_text("old intent"),
        ),
    ]


def test_sqlite_upsert_search_delete(tmp_path):
    emb = DummyEmbeddingProvider(dimension=32)
    store = SqliteVecStore(path=str(tmp_path / "t.sqlite"), dimension=32)
    store.upsert(_records(emb))
    assert sorted(store.list_ids()) == ["a", "b", "c"]

    res = store.search(emb.embed_text("remind me to call John"), top_k=3)
    assert res
    assert res[0].id == "a"
    assert res[0].status == "active"

    # status filter
    res = store.search(
        emb.embed_text("anything"), top_k=5, filters={"status": "inactive"}
    )
    assert all(r.status == "inactive" for r in res)
    assert any(r.id == "c" for r in res)

    # group filter
    res = store.search(
        emb.embed_text("anything"), top_k=5, filters={"group_intent": "email"}
    )
    assert all(r.group_intent == "email" for r in res)

    # delete
    assert store.delete(["c"]) == 1
    assert "c" not in store.list_ids()

    # idempotent upsert
    store.upsert(_records(emb))
    assert sorted(store.list_ids()) == ["a", "b", "c"]

    # health
    assert store.health_check() is True

    # delete_collection rebuilds clean
    store.delete_collection()
    assert store.list_ids() == []
