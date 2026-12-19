# Medical RAG with Qdrant

Ask health questions in plain language and get short answers that are **grounded in
MedlinePlus** and cite their sources. Built as a small production-style
retrieval-augmented generation (RAG) system: ingestion pipeline, vector database,
API, UI, Docker, tests and a retrieval benchmark against a keyword baseline.

> Portfolio project, not medical advice. Health information from
> [MedlinePlus.gov](https://medlineplus.gov), U.S. National Library of Medicine.

![The MedlinePlus health guide answering a question with cited sources](docs/screenshot.png)

## What it does

1. **Ingest:** downloads the latest MedlinePlus health topic XML (~1,000 English
   topics), turns the HTML summaries into text and splits them into
   paragraph-aware chunks.
2. **Embed and index:** embeds chunks with `BAAI/bge-small-en-v1.5` via
   [FastEmbed](https://github.com/qdrant/fastembed) (ONNX, CPU) and stores them in
   **Qdrant** with cosine distance.
3. **Retrieve:** embeds the question and fetches the top-k chunks.
4. **Generate:** Gemini answers **only** from the numbered sources and cites them
   like `[1][3]`. The API returns which sources were actually cited. Without an API
   key the system runs in retrieval-only mode.
5. **Evaluate:** a labelled set of 37 lay-language questions measures hit@k and MRR
   for dense retrieval against a BM25 baseline, with a paired bootstrap confidence
   interval.

```mermaid
flowchart LR
    X[MedlinePlus XML] --> P[parse + chunk]
    P --> E[FastEmbed<br/>bge-small-en-v1.5]
    E --> Q[(Qdrant)]
    U[Streamlit UI] -->|POST /ask| A[FastAPI]
    A -->|embed query| E
    A -->|top-k search| Q
    A -->|numbered sources| G[Gemini]
    G -->|answer with citations| A
```

## Quick start (Docker)

```bash
cp .env.example .env          # add GEMINI_API_KEY (free: https://aistudio.google.com/apikey)
docker compose up --build
```

* UI: http://localhost:8501
* API docs: http://localhost:8000/docs
* Qdrant dashboard: http://localhost:6333/dashboard

The first start downloads the data and the embedding model and builds the index,
which takes a few minutes. Later starts reuse the index. To delete everything, run `docker compose down -v`.

## Local development

```bash
uv sync
make qdrant          # Qdrant in Docker on :6333
make ingest          # or: make ingest-small (50 topics, fast)
make api             # FastAPI on :8000
make ui              # Streamlit on :8501 (second terminal)
make eval            # retrieval benchmark -> reports/retrieval_eval.md
make test lint
```

No Docker at all? Set `QDRANT_LOCATION=data/qdrant` to use Qdrant's embedded local
mode. Only one process can open it at a time, so stop the API before running
`make eval`.

### API

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What can trigger a migraine?", "top_k": 5}'
```

```json
{
  "question": "What can trigger a migraine?",
  "answer": "Common triggers include stress, lack of sleep ... [1][2]",
  "mode": "generated",
  "sources": [{"number": 1, "title": "Migraine", "url": "...", "score": 0.83, "cited": true}]
}
```

`POST /search` returns the retrieved sources only. `GET /health` reports the mode, the model and the number of indexed chunks.

## Evaluation

`data/eval/questions.jsonl` has 37 questions written the way patients ask ("it burns
when I pee"), mostly avoiding the topic name, each labelled with the MedlinePlus
topic(s) that answer it. Metrics are topic-level: hit@k means the right topic is
among the first k distinct topics retrieved, and MRR is computed over the top 10.

Results on the MedlinePlus snapshot of 19 Dec 2026 (1,017 English topics, 2,693 chunks):

| Retriever | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---|---|---|---|
| Dense (bge-small + Qdrant) | **0.53** | **0.83** | **0.89** | **0.681** |
| BM25 baseline | 0.39 | 0.75 | 0.83 | 0.578 |

36 questions were scored. One was skipped because MedlinePlus currently has no "Sunburn" topic.

**What this shows:**
* Dense retrieval is ahead on every metric: the right topic comes first in about half of the
  questions and is in the top 5 for 89% of them.
* The MRR gain is **+0.103**, but its 95% paired bootstrap interval is **[-0.040, +0.251]**.
  That includes zero, so on 36 questions the improvement is promising, not proven. A larger
  question set is needed before drawing a firm conclusion.
* The only complete miss was "Someone's face is drooping and their speech is suddenly slurred",
  which did not retrieve *Stroke* in the top 10. Lay descriptions of symptoms and the wording of
  clinical summaries can be far apart. That is exactly the case where hybrid search or a
  reranker should help.

Embedding the full corpus took about 80 s on a MacBook Air CPU inside Docker.

`make eval` writes the full report, with every question's rank, to `reports/retrieval_eval.md`.

## Design decisions

* **Paragraph-aware chunks of up to 180 words with a title header**, so each chunk
  knows which disease it belongs to. See
  [ADR 0001](docs/adr/0001-chunking-and-embeddings.md).
* **FastEmbed instead of sentence-transformers:** the same HuggingFace models, but
  on ONNX, so the image needs no PyTorch.
* **Grounded prompting:** the model must cite numbered sources and say when the
  sources don't cover the question. Citations are parsed and checked against the
  real source numbers.
* **Measured, not assumed:** dense retrieval is compared with BM25 on a fixed
  question set.
* **Testable without network:** tests use Qdrant's in-memory mode, a deterministic
  hashing embedder and a fake LLM, so CI needs no model download and no API key.

## Project layout

```
src/medrag/
  medlineplus.py  download + parse the XML
  chunking.py     paragraph-aware chunking
  embeddings.py   FastEmbed embedder (+ hashing embedder for tests)
  store.py        Qdrant wrapper
  generation.py   prompt, Gemini client, citation parsing
  pipeline.py     retrieve -> generate
  ingest.py       CLI: build the index
  evaluate.py     CLI: retrieval benchmark
  api.py          FastAPI service
  ui.py           Streamlit app
tests/            pytest suite (offline)
data/eval/        labelled questions
```

## Limitations and next steps

* English only, and only MedlinePlus summaries. It covers general health information, not clinical guidelines.
* There is no automatic evaluation of the answers yet, only of retrieval. Next steps: a faithfulness check (is every cited sentence supported by its source?) and an LLM-as-judge with spot checks.
* Hybrid search (dense + BM25/sparse vectors in Qdrant) and a cross-encoder reranker, measured
  on the same benchmark.
* More evaluation questions, for tighter confidence intervals.
* Voice questions through a speech recognition (ASR) model such as Whisper.

## Data and licence

Health topic data comes from the [MedlinePlus XML files](https://medlineplus.gov/xml.html)
provided by the U.S. National Library of Medicine. The app shows the attribution
MedlinePlus asks for. The code is released under the MIT licence.
