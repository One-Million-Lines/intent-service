from fastapi.testclient import TestClient

from intent_service.app.api.deps import get_container
from intent_service.app.main import app


def test_health():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["embedding_provider"] == "dummy"
    assert data["vector_store"] == "memory"


def test_search_requires_text():
    client = TestClient(app)
    r = client.post("/v1/intents/search", json={"text": ""})
    assert r.status_code in (400, 422)
    body = r.json()
    assert "error" in body
    assert body["error"]["code"] == "INVALID_REQUEST"


def test_search_top_k_max_enforced():
    client = TestClient(app)
    container = get_container()
    big = container.settings.top_k_max + 1
    r = client.post("/v1/intents/search", json={"text": "hello", "top_k": big})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "INVALID_REQUEST"


def test_ingest_and_search_flow(example_csv):
    client = TestClient(app)
    r = client.post(
        "/v1/intents/ingest",
        json={"file_path": str(example_csv), "replace_existing": True},
    )
    assert r.status_code == 200, r.text
    report = r.json()
    assert report["inserted"] >= 1
    assert report["rows_invalid"] == 0

    r = client.post(
        "/v1/intents/search",
        json={"text": "help me reply to this email", "top_k": 3},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["query"] == "help me reply to this email"
    assert body["top_k"] == 3
    assert len(body["matches"]) > 0
    # Filter test
    r = client.post(
        "/v1/intents/search",
        json={"text": "anything", "top_k": 5, "filters": {"group_intent": "email"}},
    )
    assert r.status_code == 200
    body = r.json()
    assert all(m["group_intent"] == "email" for m in body["matches"])


def test_invalid_json_body():
    client = TestClient(app)
    r = client.post("/v1/intents/search", json={"top_k": 3})  # missing text
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "INVALID_REQUEST"
