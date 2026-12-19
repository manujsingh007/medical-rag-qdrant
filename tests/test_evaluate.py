from medrag.evaluate import (
    EvalQuestion,
    bm25_retriever,
    dense_retriever,
    distinct_topics,
    evaluate,
    first_hit_rank,
    paired_bootstrap_mrr,
    score,
    to_markdown,
)


def test_distinct_topics_keeps_order():
    assert distinct_topics(["Gout", "Gout", "Asthma", "Gout", "Flu"]) == ["Gout", "Asthma", "Flu"]


def test_first_hit_rank_is_case_insensitive_and_capped():
    assert first_hit_rank(["Asthma", "gout"], ["Gout"]) == 2
    assert first_hit_rank(["Asthma"], ["Gout"]) is None
    assert first_hit_rank([f"T{i}" for i in range(20)], ["T15"]) is None  # beyond rank 10


def test_score():
    m = score([1, 2, None, 5])
    assert m["hit@1"] == 0.25 and m["hit@3"] == 0.5 and m["hit@5"] == 0.75
    assert abs(m["mrr"] - (1 + 0.5 + 0.2) / 4) < 1e-9


def test_paired_bootstrap_identical_systems_is_zero():
    point, low, high = paired_bootstrap_mrr([1, 2, None], [1, 2, None], n_resamples=200)
    assert point == low == high == 0.0


def test_evaluate_end_to_end_on_fixture(store, embedder, chunks):
    questions = [
        EvalQuestion("uric acid crystals in the big toe", ("Gout",)),
        EvalQuestion("wheezing during exercise", ("Asthma",)),
        EvalQuestion("a topic we don't have", ("Flu",)),
    ]
    report = evaluate(
        questions,
        {"dense": dense_retriever(store, embedder), "bm25": bm25_retriever(chunks)},
        corpus_titles={c.title for c in chunks},
    )
    assert report["n_questions"] == 2
    assert report["skipped_not_in_corpus"] == ["a topic we don't have"]
    assert report["metrics"]["dense"]["hit@1"] == 1.0
    assert "mrr_diff_dense_minus_bm25" in report
    assert "| dense |" in to_markdown(report, "hashing-256")
