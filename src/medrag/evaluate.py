"""Retrieval benchmark: dense (FastEmbed + Qdrant) vs. a BM25 keyword baseline.

Each question in ``data/eval/questions.jsonl`` lists the MedlinePlus topic title(s)
that answer it. Questions are written in lay language and mostly avoid the topic
name, so a retriever has to match meaning, not keywords. We score at topic level:

* hit@k - the right topic is among the first k distinct topics retrieved
* MRR   - mean of 1 / rank of the first right topic (0 if not in the top 10)

A paired bootstrap gives a 95% interval for the MRR difference (dense - BM25).

Usage:  uv run medrag-eval   (needs an indexed collection, see medrag-ingest)
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from medrag.chunking import Chunk
from medrag.config import get_settings
from medrag.embeddings import FastEmbedEmbedder
from medrag.store import VectorStore, make_client

KS = (1, 3, 5)
MAX_RANK = 10
_STOPWORDS = set(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "my",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "what",
        "when",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)

Retriever = Callable[[str], list[str]]  # question -> ranked chunk titles


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    expected_titles: tuple[str, ...]


def load_questions(path: Path) -> list[EvalQuestion]:
    questions = []
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            questions.append(EvalQuestion(row["question"], tuple(row["expected_titles"])))
    return questions


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def distinct_topics(titles: Sequence[str]) -> list[str]:
    seen: list[str] = []
    for t in titles:
        if t not in seen:
            seen.append(t)
    return seen


def first_hit_rank(ranked_topics: Sequence[str], expected: Sequence[str]) -> int | None:
    wanted = {e.casefold() for e in expected}
    for rank, title in enumerate(ranked_topics[:MAX_RANK], start=1):
        if title.casefold() in wanted:
            return rank
    return None


def score(ranks: Sequence[int | None]) -> dict[str, float]:
    n = len(ranks) or 1
    metrics = {f"hit@{k}": sum(1 for r in ranks if r and r <= k) / n for k in KS}
    metrics["mrr"] = sum(1 / r for r in ranks if r) / n
    return metrics


def paired_bootstrap_mrr(
    ranks_a: Sequence[int | None],
    ranks_b: Sequence[int | None],
    n_resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """MRR(a) - MRR(b) with a 95% percentile interval from resampling questions."""
    rr_a = [1 / r if r else 0.0 for r in ranks_a]
    rr_b = [1 / r if r else 0.0 for r in ranks_b]
    diffs = [a - b for a, b in zip(rr_a, rr_b, strict=True)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    point = sum(diffs) / n
    return point, means[int(0.025 * n_resamples)], means[int(0.975 * n_resamples) - 1]


def bm25_retriever(chunks: Sequence[Chunk], depth: int = 30) -> Retriever:
    index = BM25Okapi([tokenize(c.embedding_text()) for c in chunks])

    def retrieve(question: str) -> list[str]:
        scores = index.get_scores(tokenize(question))
        order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:depth]
        return [chunks[i].title for i in order]

    return retrieve


def dense_retriever(store: VectorStore, embedder, depth: int = 30) -> Retriever:
    def retrieve(question: str) -> list[str]:
        hits = store.search(embedder.embed_query(question), limit=depth)
        return [h.chunk.title for h in hits]

    return retrieve


def evaluate(
    questions: Sequence[EvalQuestion], retrievers: dict[str, Retriever], corpus_titles: set[str]
) -> dict:
    known = {t.casefold() for t in corpus_titles}
    usable = [q for q in questions if any(t.casefold() in known for t in q.expected_titles)]
    skipped = [q.question for q in questions if q not in usable]

    ranks = {
        name: [
            first_hit_rank(distinct_topics(retrieve(q.question)), q.expected_titles) for q in usable
        ]
        for name, retrieve in retrievers.items()
    }
    report = {
        "n_questions": len(usable),
        "skipped_not_in_corpus": skipped,
        "metrics": {name: score(r) for name, r in ranks.items()},
        "per_question": [
            {"question": q.question, "expected": list(q.expected_titles)}
            | {name: ranks[name][i] for name in ranks}
            for i, q in enumerate(usable)
        ],
    }
    if {"dense", "bm25"} <= ranks.keys() and usable:
        diff, low, high = paired_bootstrap_mrr(ranks["dense"], ranks["bm25"])
        report["mrr_diff_dense_minus_bm25"] = {"point": diff, "ci95": [low, high]}
    return report


def to_markdown(report: dict, embedding_model: str) -> str:
    lines = [
        "# Retrieval evaluation",
        "",
        f"{report['n_questions']} questions, topic-level metrics, embedding model "
        f"`{embedding_model}`.",
        "",
        "| Retriever | hit@1 | hit@3 | hit@5 | MRR@10 |",
        "|---|---|---|---|---|",
    ]
    for name, m in report["metrics"].items():
        lines.append(
            f"| {name} | {m['hit@1']:.2f} | {m['hit@3']:.2f} | {m['hit@5']:.2f} | {m['mrr']:.3f} |"
        )
    if diff := report.get("mrr_diff_dense_minus_bm25"):
        low, high = diff["ci95"]
        lines += [
            "",
            f"MRR difference dense - BM25: **{diff['point']:+.3f}** "
            f"(95% paired bootstrap CI [{low:+.3f}, {high:+.3f}]).",
        ]
    misses = [row["question"] for row in report["per_question"] if row.get("dense") in (None, 0)]
    if misses:
        lines += ["", "## Dense misses (not in top 10)", ""] + [f"- {q}" for q in misses]
    if report["skipped_not_in_corpus"]:
        lines += ["", "## Skipped (expected topic not in corpus)", ""]
        lines += [f"- {q}" for q in report["skipped_not_in_corpus"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Retrieval benchmark: dense vs BM25")
    parser.add_argument("--questions", type=Path, default=Path("data/eval/questions.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)
    settings = get_settings()

    store = VectorStore(make_client(settings.qdrant_location), settings.collection)
    chunks = list(store.iter_chunks())
    if not chunks:
        raise SystemExit("Collection is empty: run medrag-ingest first.")
    embedder = FastEmbedEmbedder(settings.embedding_model, cache_dir=settings.embedding_cache_dir)

    report = evaluate(
        load_questions(args.questions),
        {"dense": dense_retriever(store, embedder), "bm25": bm25_retriever(chunks)},
        corpus_titles={c.title for c in chunks},
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "retrieval_eval.json").write_text(json.dumps(report, indent=2))
    markdown = to_markdown(report, settings.embedding_model)
    (args.out / "retrieval_eval.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
