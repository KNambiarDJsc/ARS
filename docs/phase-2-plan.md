# Phase 2 -- Retrieval Laboratory

**Status: complete (2026-08-23).**

Goal, in one sentence: **make every retrieval claim testable, so no later
phase has to argue from opinion.**

Phase 1 built a pipeline and deliberately refused to say whether it
retrieves *well*. Phase 2 is the apparatus that answers that, and every
later phase depends on it: `docs/retrieval-engineering.md` forbids
replacing a chunking or fusion strategy without measuring the one it
replaces, and `docs/self-learning.md` makes offline quality and
reproducibility promotion gates. Neither rule means anything without a
benchmark behind it.

Canonical spec: `method.txt` PHASE 2, RETRIEVAL LABORATORY, BASELINE
EXPERIMENTS, EVALUATION, FAILURE TAXONOMY.
Ground-truth decision: `docs/decisions/007-benchmark-ground-truth.md`.

## What landed

| Deliverable | Where |
|---|---|
| Five registries (chunking, embedding, retriever, reranker, controller) | `core/registry.py`, `evaluation/registries.py` |
| Benchmark dataset format + a 12-item dataset over `sample_data/` | `evaluation/datasets/` |
| Retrieval metrics: Recall@5/10/20, MRR, NDCG@5/10, Hit Rate | `evaluation/metrics/retrieval.py` |
| Context, citation, and abstention metrics | `evaluation/metrics/answers.py` |
| System metrics: p50/p95/p99 total and per component | `evaluation/metrics/system.py` |
| Experiment runner over the real query pipeline | `evaluation/experiments/runner.py` |
| Deterministic failure labelling against the taxonomy | `evaluation/failure_analysis/labeler.py` |
| Comparison tables, failure reports, Pareto frontiers | `evaluation/experiments/reports.py`, `pareto.py` |
| Result persistence with dataset and component versions | `evaluation/experiments/store.py`, migration `68fd3dc4d6fd` |
| `arip evaluate`, `arip experiment run/compare/registries` | `apps/cli/main.py` |
| A committed baseline report | `docs/reports/baselines-sample-corpus.md` |

## The decision everything else follows from

Ground truth is a **document plus a quoted span**, never a chunk ID.

Chunk IDs in ARIP derive from content, so changing the chunker changes
every ID in the corpus. A dataset labelled with IDs would be valid for
exactly one chunking configuration — and would report Recall@10 = 0.0 for
any experiment that varied chunk size, making the laboratory structurally
incapable of running the chunking benchmark `method.txt` asks for. The
full argument, including the failure mode this accepts and the three
alternatives rejected, is in ADR 007.

## Three bugs the first real run surfaced

Worth recording, because each produced a plausible-looking number:

1. **The first configuration in a suite paid a cold-start cost the rest
   inherited for free**, so the benchmark was partly ranking configurations
   by the order they happened to run in. Fixed with a discarded warm-up
   pass per experiment.
2. **Unanswerable items were averaged into Recall**, capping it below 1.0
   permanently by an amount that depended on how many such items the
   dataset held. Retrieval metrics now average over answerable items only;
   abstention averages over all of them, since it is meaningless without
   both kinds present.
3. **One unbuildable configuration aborted the whole suite**, discarding
   three good results because a fourth needed an uninstalled optional
   dependency. A skipped configuration is now named in the report with its
   reason — absent is not the same as having lost.

## What Phase 2 deliberately does not measure

- **Answer correctness and faithfulness.** Both need a judge; the only
  judge available before Phase 6's deterministic verifier is an LLM, which
  would put non-determinism inside the measuring instrument and break the
  reproducibility gate. `evaluation/generation/base.py` holds the interface;
  ADR 007 holds the argument.
- **Agent metrics** (hop count, recovery rate, premature termination rate,
  trajectory success): need the Phase 4 controllers.
- **Adaptive metrics** (evidence gained per action / token / ms / dollar,
  actions avoided, stopping accuracy): need the Phase 7 Evidence-Delta
  Engine. These are the metrics that will test the project's core
  hypothesis, and they are the reason the trajectory ledger has been
  recording since Phase 1.
- **Baselines B5-B8** (graph, temporal, fixed agentic, adaptive agentic):
  need Phases 4, 7, and 8. Registering them now with nothing behind them
  would produce numbers that look like results.
- **Cost.** Every run so far cost nothing, because no networked provider
  has been called. The column exists and reads 0.0000 honestly.

## How to run it

```bash
arip experiment run                     # the B1-B4 baselines
arip experiment run my-suite.json       # your own configurations
arip evaluate                           # score the current settings
arip experiment compare                 # every stored result
arip experiment registries              # what names are available
```

## The result that matters most right now

On the offline stack, **BM25 beats hybrid and dense**. That is not a
finding about retrieval architecture — it is the laboratory correctly
reporting that `HashingEmbeddingProvider` is a bad embedder, which is
exactly what it was designed to be. Dense retrieval over hashed
bag-of-words is a worse BM25.

Read it as a sanity check that the harness measures something real, and as
the strongest argument yet for clearing the networked-provider gap in
`docs/HANDOFF.md` before drawing any conclusion about retrieval quality.
Every report carries that warning automatically when an offline component
is detected.
