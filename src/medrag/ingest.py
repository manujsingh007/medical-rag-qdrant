"""Build the Qdrant index: download -> parse -> chunk -> embed -> upsert.

Usage:
    uv run medrag-ingest                 # download the latest XML and index it
    uv run medrag-ingest --xml FILE      # index an XML file you already have
    uv run medrag-ingest --limit 50      # quick run on the first 50 topics
    uv run medrag-ingest --skip-if-exists
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from medrag.chunking import chunk_topics
from medrag.config import get_settings
from medrag.embeddings import FastEmbedEmbedder
from medrag.medlineplus import download_latest, parse_topics
from medrag.store import VectorStore, make_client, wait_for_server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--xml", type=Path, help="MedlinePlus health topic XML file")
    parser.add_argument("--limit", type=int, help="only index the first N topics")
    parser.add_argument(
        "--skip-if-exists", action="store_true", help="do nothing if the collection has points"
    )
    args = parser.parse_args(argv)
    settings = get_settings()

    client = make_client(settings.qdrant_location)
    if settings.qdrant_location.startswith("http"):
        wait_for_server(client)
    store = VectorStore(client, settings.collection)

    if args.skip_if_exists and store.count() > 0:
        print(f"Collection '{settings.collection}' already has {store.count()} chunks, skipping.")
        return

    xml_path = args.xml or download_latest(settings.data_dir / "raw")
    print(f"Parsing {xml_path} ...")
    topics = parse_topics(xml_path)
    if args.limit:
        topics = topics[: args.limit]
    chunks = chunk_topics(topics, settings.chunk_words, settings.chunk_overlap_words)
    print(f"{len(topics)} English topics -> {len(chunks)} chunks")

    print(f"Embedding with {settings.embedding_model} ...")
    started = time.perf_counter()
    embedder = FastEmbedEmbedder(settings.embedding_model, cache_dir=settings.embedding_cache_dir)
    vectors = embedder.embed_documents([c.embedding_text() for c in chunks])
    print(f"Embedded in {time.perf_counter() - started:.1f}s")

    store.recreate(embedder.dim)
    store.upsert(chunks, vectors)
    print(f"Indexed {store.count()} chunks into '{settings.collection}'.")


if __name__ == "__main__":
    main()
