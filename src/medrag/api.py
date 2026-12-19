"""FastAPI service: POST /ask, POST /search, GET /health."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from medrag.config import get_settings
from medrag.pipeline import RAGPipeline, build_pipeline
from medrag.store import SearchHit


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int | None = Field(default=None, ge=1, le=10)


class Source(BaseModel):
    number: int
    title: str
    url: str
    text: str
    score: float
    cited: bool = False


class AskResponse(BaseModel):
    question: str
    answer: str | None
    mode: Literal["generated", "retrieval_only"]
    sources: list[Source]
    error: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]
    mode: Literal["generated", "retrieval_only"]
    embedding_model: str
    llm_model: str | None
    indexed_chunks: int


def _sources(hits: list[SearchHit], cited: list[int] | None = None) -> list[Source]:
    cited_set = set(cited or [])
    return [
        Source(
            number=i,
            title=h.chunk.title,
            url=h.chunk.url,
            text=h.chunk.text,
            score=round(h.score, 4),
            cited=i in cited_set,
        )
        for i, h in enumerate(hits, start=1)
    ]


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline or build_pipeline(get_settings())
        yield

    app = FastAPI(title="MedlinePlus RAG", version="0.1.0", lifespan=lifespan)

    def get_pipeline(request: Request) -> RAGPipeline:
        return request.app.state.pipeline

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        p = get_pipeline(request)
        return HealthResponse(
            status="ok",
            mode=p.mode,
            embedding_model=p.embedder.name,
            llm_model=p.generator.name if p.generator else None,
            indexed_chunks=p.store.count(),
        )

    @app.post("/search", response_model=list[Source])
    def search(body: AskRequest, request: Request) -> list[Source]:
        p = get_pipeline(request)
        _require_index(p)
        return _sources(p.retrieve(body.question, body.top_k))

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request) -> AskResponse:
        p = get_pipeline(request)
        _require_index(p)
        result = p.ask(body.question, body.top_k)
        return AskResponse(
            question=result.question,
            answer=result.answer,
            mode=result.mode,
            sources=_sources(result.sources, result.cited),
            error=result.error,
        )

    return app


def _require_index(p: RAGPipeline) -> None:
    if p.store.count() == 0:
        raise HTTPException(status_code=503, detail="Index is empty: run medrag-ingest first")


app = create_app()
