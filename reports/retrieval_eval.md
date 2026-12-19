# Retrieval evaluation

36 questions, topic-level metrics, embedding model `BAAI/bge-small-en-v1.5`.

| Retriever | hit@1 | hit@3 | hit@5 | MRR@10 |
|---|---|---|---|---|
| dense | 0.53 | 0.83 | 0.89 | 0.681 |
| bm25 | 0.39 | 0.75 | 0.83 | 0.578 |

MRR difference dense - BM25: **+0.103** (95% paired bootstrap CI [-0.040, +0.251]).

## Dense misses (not in top 10)

- Someone's face is drooping and their speech is suddenly slurred. What is happening?

## Skipped (expected topic not in corpus)

- My skin is red and painful after spending too long at the beach without protection.
