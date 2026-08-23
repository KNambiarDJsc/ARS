# Retrieval engineering rules

The standing workflow for anyone (human or agent) changing a retrieval,
chunking, or fusion strategy in this repo. These rules apply from Phase 1
onward — the first `HybridRetriever` is already a strategy change and is
already subject to them.

## Path note

These rules were written against a document layout that differs from this
repo. The canonical locations here are:

| Referenced as | Actually lives at |
|---|---|
| `knowledge/strategies/chunking.md` | `method.txt` (chunking sections) — a dedicated strategy note lands with Phase 2's chunking registry |
| `knowledge/strategies/retrieval.md` | `method.txt` (retrieval fabric sections) — same |
| `schemas/evidence.json` | `core/schemas/evidence.py` (Pydantic is the source of truth; JSON Schema is generated from it, never hand-maintained) |

## Workflow

1. Read the relevant strategy sections of `method.txt` and
   `core/schemas/evidence.py` before writing code.
2. Identify the query class and answer contract affected.
3. Preserve canonical source versions; record parser / chunker / embedding
   / index versions on everything produced.
4. Implement the smallest strategy behind an interface
   (`retrieval/interfaces/retriever.py`, `ingestion/chunking/base.py`).
5. Add recall, precision, latency, timeout, and provenance tests.
6. Compare against the current baseline **before** changing any default.

## Retrieval rules

- Run lexical, dense, temporal, SQL/PostGIS, graph, and Markdown branches
  only when the answer contract requires them.
- Run independent branches concurrently.
- Normalize every branch output to `EvidenceCandidate`. Never fuse raw
  text — this is the boundary that keeps fusion code from special-casing a
  retrieval method.
- Reciprocal-rank fusion is the default, because it is transparent.
- Rerank the shortlist only.
- Apply parent expansion **after** candidate selection, never before.
- Use MMR or an explicit diversity constraint when many candidates come
  from one source.

## Chunking rules

Maintain these as **separate projections**, never as replacements for one
another: atomic citation spans, passage chunks, parent sections,
proposition records, table rows, code/AST records, spatial features, and
event/version records. (`ChunkType` in `core/schemas/enums.py` is this
list.)

Never swap one projection for another without measuring citation coverage
and recall first.

## Performance rules

- Cache normalized queries, retrieval candidates, evidence packets, and
  model prefixes — keyed by explicit corpus / index / model / policy
  versions, so a stale artifact can never be served under a new generation.
- A query-path request may never trigger an index rebuild.
- Trace every branch timeout and every cache decision.

## Required output from any strategy change

Report all of it, every time:

- the changed strategy
- versions (parser, chunker, embedding, index, policy)
- affected query classes
- benchmark deltas against baseline
- p50 / p95 latency
- memory and cost impact
- known failure modes

A strategy change with no measured baseline comparison does not land. This
is method.txt rule 20: optimize for experimentally measurable improvement.

## Relationship to the learning plane

Every one of these numbers is also a training signal. A strategy change
evaluated by hand today is the same comparison the promotion gates in
`docs/self-learning.md` automate later — so record the benchmark deltas in
a form the `EvaluationResult` schema can hold, rather than only in a PR
description.
