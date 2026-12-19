import math

from medrag.generation import NO_CONTEXT_ANSWER, build_prompt, cited_sources
from medrag.pipeline import RAGPipeline
from medrag.store import VectorStore, make_client


def test_hashing_embedder_is_normalised_and_deterministic(embedder):
    a, b = embedder.embed_documents(["uric acid crystals", "uric acid crystals"])
    assert a == b
    assert math.isclose(sum(v * v for v in a), 1.0)


def test_store_roundtrip_and_count(store, chunks):
    assert store.count() == len(chunks)
    assert {c.id for c in store.iter_chunks()} == {c.id for c in chunks}


def test_retrieval_finds_the_right_topic(pipeline):
    hits = pipeline.retrieve("uric acid crystals in the big toe joint")
    assert hits[0].chunk.title == "Gout"
    hits = pipeline.retrieve("wheezing and shortness of breath during exercise")
    assert hits[0].chunk.title == "Asthma"


def test_ask_sends_numbered_sources_and_returns_citations(pipeline, fake_generator):
    answer = pipeline.ask("What causes gout?")
    assert answer.mode == "generated"
    assert answer.cited == [1]
    system, prompt = fake_generator.calls[0]
    assert "ONLY the numbered sources" in system
    assert prompt.count("\n[") >= 1 and "Question: What causes gout?" in prompt


def test_retrieval_only_mode_without_generator(embedder, store):
    answer = RAGPipeline(embedder, store, generator=None).ask("kidney stone pain")
    assert answer.mode == "retrieval_only"
    assert answer.answer is None
    assert answer.sources[0].chunk.title == "Kidney Stones"


def test_empty_index_gives_no_context_answer(embedder, fake_generator):
    empty = VectorStore(make_client(":memory:"), "empty")
    empty.recreate(embedder.dim)
    answer = RAGPipeline(embedder, empty, fake_generator).ask("anything")
    assert answer.answer == NO_CONTEXT_ANSWER
    assert fake_generator.calls == []


def test_cited_sources_parsing():
    text = "A [1]. B [2, 3]. C [3][9]. D [0]."
    assert cited_sources(text, n_sources=3) == [1, 2, 3]


def test_build_prompt_numbers_sources(pipeline):
    hits = pipeline.retrieve("migraine triggers", top_k=2)
    prompt = build_prompt("What triggers migraines?", hits)
    assert "[1] " in prompt and "[2] " in prompt and "[3] " not in prompt


class _FailingGenerator:
    name = "failing"

    def generate(self, system: str, prompt: str) -> str:
        raise RuntimeError("404 NOT_FOUND model retired")


def test_generation_failure_falls_back_to_sources(embedder, store):
    answer = RAGPipeline(embedder, store, _FailingGenerator()).ask("kidney stone pain")
    assert answer.mode == "retrieval_only"
    assert answer.answer is None
    assert "model retired" in answer.error
    assert answer.sources
