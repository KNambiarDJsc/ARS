# Experiment report: baselines

- Dataset: `sample-corpus` v1 (12 items, 11 answerable)
- Run: 2026-08-23T06:20:33.961409+00:00
- Configurations: 3

> **These numbers do not describe production quality.** The run used `extractive`, `hashing/bow-bigram/1024` -- offline stand-ins with genuinely worse retrieval quality (`docs/decisions/006-phase-1-stack.md`, decision 5). Comparisons *between rows* are valid, because every row used the same components. Any absolute reading, and in particular any conclusion about dense retrieval, is measuring the stand-in.

> **Not run:** `B4-hybrid-rerank` (RERANKER_PROVIDER=cross_encoder needs sentence-transformers. Install it with `uv pip install -e ".[rerank]"`, or set RERANKER_PROVIDER=voyage to rerank over the API, or RERANKER_PROVIDER=none to run without reranking.). These configurations are absent from every table below, which is not the same as having lost.

## Comparison

| experiment | recall@10 | ndcg@10 | mrr | context_precision | citation_accuracy | citation_completeness | abstention_correct | p95 ms |
|---|---|---|---|---|---|---|---|---|
| B1-bm25 | 1.000 | 0.837 | 0.791 | 0.117 | 0.788 | 0.955 | 1.000 | 4 |
| B3-hybrid | 1.000 | 0.813 | 0.758 | 0.109 | 0.788 | 0.955 | 1.000 | 7 |
| B2-dense | 1.000 | 0.782 | 0.720 | 0.109 | 0.788 | 1.000 | 1.000 | 4 |

Retrieval and citation columns are averaged over answerable items only; `abstention_correct` is averaged over all of them. `context_precision` has a ceiling of `expectations / packet size`, so it is comparable between rows and meaningless as an absolute grade -- see `evaluation/metrics/answers.py`.

## Pareto frontier

Quality axis: `ndcg@10` (maximize). Latency axis: total p95 ms (minimize). Cost axis: USD/query (minimize).

**On the frontier** -- no other configuration is at least as good everywhere and better somewhere:

| experiment | quality | p95 ms | cost |
|---|---|---|---|
| B1-bm25 | 0.837 | 4 | 0.0000 |

**Dominated** -- strictly worse than something else:

| experiment | quality | p95 ms | dominated by |
|---|---|---|---|
| B2-dense | 0.782 | 4 | B1-bm25 |
| B3-hybrid | 0.813 | 7 | B1-bm25 |

## Failures by label

_No failures labelled._

## Component versions

| experiment | chunker | controller | embedding | llm | reranker | retriever | vector_store |
|---|---|---|---|---|---|---|---|
| B1-bm25 | recursive/1/512/64 | baseline | hashing/bow-bigram/1024 | extractive | none | bm25 | memory |
| B2-dense | recursive/1/512/64 | baseline | hashing/bow-bigram/1024 | extractive | none | dense | memory |
| B3-hybrid | recursive/1/512/64 | baseline | hashing/bow-bigram/1024 | extractive | none | bm25+dense | memory |

## Worst queries per configuration

### B1-bm25

_No labelled failures._

### B2-dense

_No labelled failures._

### B3-hybrid

_No labelled failures._

