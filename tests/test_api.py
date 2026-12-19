from fastapi.testclient import TestClient

from medrag.api import create_app
from medrag.pipeline import RAGPipeline
from medrag.store import VectorStore, make_client


def test_health(pipeline, chunks):
    with TestClient(create_app(pipeline)) as client:
        body = client.get("/health").json()
    assert body == {
        "status": "ok",
        "mode": "generated",
        "embedding_model": "hashing-256",
        "llm_model": "fake",
        "indexed_chunks": len(chunks),
    }


def test_ask_returns_answer_and_marks_cited_sources(pipeline):
    with TestClient(create_app(pipeline)) as client:
        response = client.post(
            "/ask", json={"question": "uric acid crystals in the toe", "top_k": 3}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].endswith("[1].")
    assert len(body["sources"]) == 3
    assert [s["cited"] for s in body["sources"]] == [True, False, False]
    assert body["sources"][0]["title"] == "Gout"


def test_search_returns_sources_only(pipeline):
    with TestClient(create_app(pipeline)) as client:
        body = client.post("/search", json={"question": "kidney stone pain"}).json()
    assert body[0]["title"] == "Kidney Stones"


def test_validation_errors(pipeline):
    with TestClient(create_app(pipeline)) as client:
        assert client.post("/ask", json={"question": "hi"}).status_code == 422
        assert (
            client.post("/ask", json={"question": "valid question", "top_k": 50}).status_code == 422
        )


def test_empty_index_returns_503(embedder):
    empty = VectorStore(make_client(":memory:"), "empty")
    with TestClient(create_app(RAGPipeline(embedder, empty))) as client:
        assert client.post("/ask", json={"question": "what is gout"}).status_code == 503
