from intent_service.app.domain.models import EmbeddedIntentRecord
from intent_service.app.embeddings.dummy_provider import DummyEmbeddingProvider
from intent_service.app.storage.memory_store import MemoryVectorStore


def _embedded(text, group="g", action="a", metadata=None, embedder=None):
    embedder = embedder or DummyEmbeddingProvider(dimension=16)
    return EmbeddedIntentRecord(
        id=f"{text}|{group}|{action}",
        intent_text=text,
        group_intent=group,
        action_name=action,
        metadata=metadata or {},
        embedding=embedder.embed_text(text),
    )


def test_upsert_and_search_returns_self_first():
    emb = DummyEmbeddingProvider(dimension=16)
    store = MemoryVectorStore()
    recs = [
        _embedded("remind me to call John", "reminders", "create_reminder", embedder=emb),
        _embedded("draft a reply", "email", "draft_reply", embedder=emb),
    ]
    store.upsert(recs)
    assert len(store) == 2
    q = emb.embed_text("remind me to call John")
    res = store.search(q, top_k=2)
    assert res[0].intent_text == "remind me to call John"
    assert 0.0 <= res[0].score <= 1.0
    assert res[0].score >= res[1].score


def test_upsert_idempotent_same_id():
    emb = DummyEmbeddingProvider(dimension=8)
    store = MemoryVectorStore()
    store.upsert([_embedded("hi", embedder=emb)])
    store.upsert([_embedded("hi", embedder=emb)])
    assert len(store) == 1


def test_search_filters_by_group():
    emb = DummyEmbeddingProvider(dimension=16)
    store = MemoryVectorStore()
    store.upsert([
        _embedded("remind me", "reminders", "create_reminder", embedder=emb),
        _embedded("draft reply", "email", "draft_reply", embedder=emb),
    ])
    res = store.search(emb.embed_text("anything"), top_k=5, filters={"group_intent": "email"})
    assert len(res) == 1
    assert res[0].group_intent == "email"


def test_delete_collection():
    store = MemoryVectorStore()
    store.upsert([_embedded("hi")])
    store.delete_collection()
    assert len(store) == 0
    assert store.health_check() is True
