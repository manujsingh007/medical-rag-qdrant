"""Thin wrapper around a Qdrant collection of chunks."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass

from qdrant_client import QdrantClient, models

from medrag.chunking import Chunk


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


def make_client(location: str) -> QdrantClient:
    """``http(s)://...`` -> server, ``:memory:`` -> in-process, anything else -> local folder."""
    if location == ":memory:":
        return QdrantClient(":memory:")
    if location.startswith(("http://", "https://")):
        return QdrantClient(url=location)
    return QdrantClient(path=location)


def wait_for_server(client: QdrantClient, timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            client.get_collections()
            return
        except Exception:
            if time.monotonic() > deadline:
                raise
            time.sleep(2)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"medrag:{chunk_id}"))


def _payload(chunk: Chunk) -> dict:
    payload = asdict(chunk)
    payload["also_called"] = list(chunk.also_called)
    return payload


def _chunk_from_payload(payload: dict) -> Chunk:
    data = dict(payload)
    data["also_called"] = tuple(data.get("also_called") or ())
    return Chunk(**data)


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self.client = client
        self.collection = collection

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def count(self) -> int:
        if not self.exists():
            return 0
        return self.client.count(self.collection, exact=True).count

    def recreate(self, dim: int) -> None:
        if self.exists():
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )

    def upsert(
        self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]], batch_size: int = 256
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        for start in range(0, len(chunks), batch_size):
            points = [
                models.PointStruct(id=_point_id(c.id), vector=list(v), payload=_payload(c))
                for c, v in zip(
                    chunks[start : start + batch_size],
                    vectors[start : start + batch_size],
                    strict=True,
                )
            ]
            self.client.upsert(self.collection, points=points)

    def search(self, vector: Sequence[float], limit: int = 5) -> list[SearchHit]:
        response = self.client.query_points(
            self.collection, query=list(vector), limit=limit, with_payload=True
        )
        return [
            SearchHit(chunk=_chunk_from_payload(p.payload or {}), score=float(p.score))
            for p in response.points
        ]

    def iter_chunks(self, batch_size: int = 512) -> Iterator[Chunk]:
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=batch_size, offset=offset, with_payload=True
            )
            for p in points:
                yield _chunk_from_payload(p.payload or {})
            if offset is None:
                break
