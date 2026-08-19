# Latency budgets

Source of truth: the table below mirrors the ARS Retrieval System skill's
default latency budgets. `core/config/settings.py` exposes the
cross-cutting knobs (`max_latency_ms`, `retrieval_top_k`, `rerank_top_k`,
evidence-delta thresholds); per-component budgets below are enforced where
each component is implemented (Phase 1+ for retrieval branches, Phase 4+
for path-level budgets).

| Component | Soft target | Hard behavior |
|---|---|---|
| Normalization/classification | 15–150 ms | Fall back to deterministic heuristics |
| Cache lookup | 5–20 ms | Continue on miss |
| BM25/FTS | 100 ms | Cancel and trace timeout |
| Dense ANN | 150 ms | Continue with lexical/structured branches |
| SQL/PostGIS | 250 ms | Read-only timeout; never run unbounded queries |
| Graph | 150 ms | Use materialized adjacency tables first |
| Reranker | 250 ms | Skip for low-risk/shortlist cases |
| Fast path before generation | <500 ms p95 | Return partial/abstain if unavailable |
| Hybrid path before generation | <2.5 s p95 | Enforce deadline |
| Deep path | 5–15 s hard deadline | Return verified partial answer or abstain |

## Enforcement approach (planned, Phase 1+)

- Every `Retriever.retrieve()` call receives an explicit `deadline_ms` and
  must return `RetrievalResult(succeeded=False, timed_out=True)` on
  timeout rather than raising or hanging — see
  `retrieval/interfaces/retriever.py`.
- Parallel retrieval branches run concurrently (`asyncio.gather` /
  `asyncio.wait` with per-branch timeouts in Phase 1); a slow/failed branch
  is visible in the trace and never silently treated as "no evidence".
- Latency is measured independently per component (parsing, embedding,
  sparse, dense, fusion, reranking, graph, SQL, evidence processing,
  generation) and recorded on `TraceEvent.latency_ms` — no premature
  optimization before these measurements exist (Phase 2 evaluation suite
  is what proves whether a budget is actually being met).
