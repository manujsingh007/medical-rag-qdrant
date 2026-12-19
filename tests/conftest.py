from pathlib import Path

import pytest

from medrag.chunking import chunk_topics
from medrag.embeddings import HashingEmbedder
from medrag.medlineplus import parse_topics
from medrag.pipeline import RAGPipeline
from medrag.store import VectorStore, make_client

FIXTURE_XML = Path(__file__).parent / "fixtures" / "mini_topics.xml"


class FakeGenerator:
    name = "fake"

    def __init__(self, reply: str = "Gout is caused by uric acid crystals [1].") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        return self.reply


@pytest.fixture
def topics():
    return parse_topics(FIXTURE_XML)


@pytest.fixture
def chunks(topics):
    return chunk_topics(topics)


@pytest.fixture
def embedder():
    return HashingEmbedder(dim=256)


@pytest.fixture
def store(chunks, embedder):
    s = VectorStore(make_client(":memory:"), "test")
    s.recreate(embedder.dim)
    s.upsert(chunks, embedder.embed_documents([c.embedding_text() for c in chunks]))
    return s


@pytest.fixture
def fake_generator():
    return FakeGenerator()


@pytest.fixture
def pipeline(embedder, store, fake_generator):
    return RAGPipeline(embedder, store, fake_generator, top_k=3)
