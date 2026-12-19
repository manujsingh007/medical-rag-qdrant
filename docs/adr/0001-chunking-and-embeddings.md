# ADR 0001: Chunking and embedding model

Status: accepted, Dec 2026

## Context

MedlinePlus topic summaries are short (often 150–600 words) and written as a few
paragraphs or bullet lists. Users ask in lay language ("it burns when I pee"),
which rarely matches the topic title ("Urinary Tract Infections").

## Decision

**Chunking.** Paragraph-aware packing up to 180 words. A paragraph longer than
that is split with a 40-word sliding overlap. A short previous paragraph (≤ 40
words, often an intro line such as "Symptoms include:") is carried into the next
chunk. Every chunk is embedded together with a header made of the topic title and
its "also called" synonyms, so that a chunk about treatment still carries the
disease name.

**Embeddings.** `BAAI/bge-small-en-v1.5` (384 dims) through Qdrant's FastEmbed.
It is small enough to embed the whole corpus on a laptop CPU in a few minutes and
runs on ONNX, so the Docker image does not need PyTorch. Cosine distance in Qdrant.

**Baseline.** BM25 over the same chunks (`rank-bm25`) so the value of dense
retrieval is measured, not assumed (`medrag-eval`).

## Consequences

* The index is rebuilt from scratch on each ingest; at ~1,000 topics that takes minutes.
* Chunk size and model are env settings, so alternatives can be compared with the
  same benchmark.
* Not yet done: hybrid (dense + sparse) search and a cross-encoder reranker. Both
  are natural next steps once the benchmark shows where dense retrieval misses.
