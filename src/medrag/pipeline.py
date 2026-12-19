"""Retrieve-then-generate pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from medrag.config import Settings
from medrag.embeddings import Embedder, FastEmbedEmbedder
from medrag.generation import (
    NO_CONTEXT_ANSWER,
    SYSTEM_PROMPT,
    GeminiGenerator,
    Generator,
    build_prompt,
    cited_sources,
)
from medrag.store import SearchHit, VectorStore, make_client

logger = logging.getLogger(__name__)


@dataclass
class Answer:
    question: str
    answer: str | None
    sources: list[SearchHit]
    cited: list[int] = field(default_factory=list)
    mode: Literal["generated", "retrieval_only"] = "generated"
    error: str | None = None


class RAGPipeline:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        generator: Generator | None = None,
        top_k: int = 5,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.top_k = top_k

    @property
    def mode(self) -> Literal["generated", "retrieval_only"]:
        return "generated" if self.generator else "retrieval_only"

    def retrieve(self, question: str, top_k: int | None = None) -> list[SearchHit]:
        vector = self.embedder.embed_query(question)
        return self.store.search(vector, limit=top_k or self.top_k)

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        hits = self.retrieve(question, top_k)
        if self.generator is None:
            return Answer(question, None, hits, mode="retrieval_only")
        if not hits:
            return Answer(question, NO_CONTEXT_ANSWER, hits)
        try:
            text = self.generator.generate(SYSTEM_PROMPT, build_prompt(question, hits))
        except Exception as exc:  # LLM outage, bad key, retired model ...
            logger.exception("Answer generation failed")
            return Answer(
                question, None, hits, mode="retrieval_only", error=f"{type(exc).__name__}: {exc}"
            )
        return Answer(question, text, hits, cited=cited_sources(text, len(hits)))


def build_pipeline(settings: Settings) -> RAGPipeline:
    embedder = FastEmbedEmbedder(settings.embedding_model, cache_dir=settings.embedding_cache_dir)
    store = VectorStore(make_client(settings.qdrant_location), settings.collection)
    generator = (
        GeminiGenerator(settings.gemini_api_key, settings.gemini_model)
        if settings.gemini_api_key
        else None
    )
    return RAGPipeline(embedder, store, generator, top_k=settings.top_k)
