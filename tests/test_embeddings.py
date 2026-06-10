from intent_service.app.embeddings.dummy_provider import DummyEmbeddingProvider


def test_dummy_dimension():
    p = DummyEmbeddingProvider(dimension=32)
    assert p.dimension == 32
    v = p.embed_text("hello")
    assert len(v) == 32


def test_dummy_deterministic():
    p = DummyEmbeddingProvider(dimension=16)
    assert p.embed_text("hello") == p.embed_text("hello")
    assert p.embed_text("hello") != p.embed_text("world")


def test_dummy_batch():
    p = DummyEmbeddingProvider(dimension=8)
    vs = p.embed_texts(["a", "b", "c"])
    assert len(vs) == 3
    assert all(len(v) == 8 for v in vs)
