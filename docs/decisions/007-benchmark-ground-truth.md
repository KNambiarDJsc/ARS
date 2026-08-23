# ADR 007 — Benchmark ground truth is a text span, not a chunk ID

Status: accepted
Date: 2026-08-23
Extends: ADR 006 (Phase 1 stack).

## Context

Phase 2 is the Retrieval Laboratory. Its entire purpose is to answer
questions Phase 1 deliberately refused to answer — does reranking help,
does hybrid beat BM25 alone, is 512 tokens the right chunk size, is the
recursive chunker better than a markdown-aware one — with numbers instead
of opinions.

That requires a benchmark dataset: queries paired with a statement of what
a correct retrieval would have returned. The obvious way to express that
pairing is a list of relevant chunk IDs per query, which is what most RAG
evaluation harnesses do.

It is also unusable here, for a reason specific to what this laboratory is
for.

## The problem with chunk IDs

Chunk IDs in ARIP are derived from content
(`core.provenance.ids.chunk_id` = UUID5 over document ID + content hash +
ordinal). That is deliberate — see ADR 006 and the ingestion pipeline — and
it means **changing the chunker changes every chunk ID in the corpus.**

So a dataset labelled with chunk IDs is valid for exactly one chunking
configuration. The moment an experiment varies `chunk_target_tokens` from
512 to 256, every ground-truth ID stops resolving, and the harness reports
Recall@10 = 0.0 for a configuration that may well be better. The benchmark
would be structurally incapable of measuring the thing `method.txt` most
wants measured:

> 2. Chunking benchmark

Re-labelling the dataset per configuration is not a fix. Ground truth that
moves when the system under test moves is not ground truth.

## Decision

**A dataset item names the source document and quotes a span of its text.**

```json
{
  "id": "latency-after-migration",
  "query": "What is the p95 read latency after the cold-tier migration?",
  "expectations": [
    {
      "source_filename": "storage-tiering-review.md",
      "must_contain": "p95 read latency is now 118 ms",
      "relevance": 3
    }
  ]
}
```

A retrieved chunk **satisfies** an expectation when it comes from the named
document and its content contains the quoted span (normalized for
whitespace). Recall@k, MRR, NDCG@k, and Hit Rate are then computed over
*expectations satisfied*, not over IDs matched.

Consequences that follow directly:

- The dataset is **chunker-independent**. The same file evaluates a
  512-token recursive chunker, a 256-token one, and a markdown-aware one,
  and the numbers are comparable across all three. This is the whole point.
- It is also **embedder-independent, retriever-independent, and
  index-independent**, so a single dataset serves every axis of the
  laboratory.
- Authoring a dataset item means reading the source and copying a sentence,
  which is more work than pasting an ID and is *why* the ground truth is
  trustworthy: the author had to look at the document.
- Graded relevance (`relevance`, 0–3) makes NDCG meaningful rather than a
  relabelled Recall.

### The failure mode this accepts

A chunker that splits mid-span makes an expectation unsatisfiable: neither
half contains the whole quote, so a genuinely-correct retrieval scores
zero. That is a real cost, and it is accepted for two reasons.

First, it is *detectable* rather than silent. The harness reports
`unsatisfiable_expectations` per run, so a config that mangles the corpus
shows up as an explicit warning rather than as a mysterious quality drop.

Second, spans are chosen short — a single clause carrying the fact, not a
paragraph — which makes a mid-span split unlikely at any sane chunk size.
`docs/sample-corpus.md` records that as a rule for anyone adding items.

## What Phase 2 measures, and what it cannot yet

`method.txt`'s EVALUATION section lists the eventual full metric set. Most
of it depends on machinery later phases build, so Phase 2 implements what
is measurable *now* and refuses to approximate the rest:

| Family | Phase 2 | Why |
|---|---|---|
| Retrieval — Recall@k, MRR, NDCG@k, Hit Rate | **yes** | needs only the dataset and a retriever |
| Context — precision, recall | **yes** | computed over the optimized packet |
| Citation — accuracy, completeness | **yes** | deterministic: does the citation point at a document that satisfies an expectation |
| System — p50/p95/p99, per-stage latency, cost | **yes** | already recorded per query in Phase 1 |
| Answer correctness, faithfulness | **no** | needs an LLM judge; see below |
| Agent metrics — hop count, recovery rate, premature termination | **no** | needs the controllers (Phase 4) and the delta engine (Phase 7) |
| Adaptive metrics — evidence gained per action/token/ms/$ | **no** | needs the Evidence-Delta Engine (Phase 7) |

**Answer correctness and faithfulness are deferred deliberately, not
forgotten.** Both require a judge, and the only judges available are an LLM
(network, cost, and non-determinism in the *measuring instrument*) or a
human. A benchmark whose numbers move when the judge model is updated
cannot support the promotion gates in `docs/self-learning.md`, which
require reproducibility. The `Judge` interface exists in
`evaluation/generation/base.py` so Phase 6's deterministic verifier — which
checks claims against evidence mechanically — can implement it and give
these metrics a reproducible basis.

Citation accuracy is implemented now precisely because it *is*
deterministic: a citation either points at a document that satisfies an
expectation, or it does not.

## Alternatives rejected

**Chunk IDs.** The reason for this ADR. Fine for a system with one fixed
chunker; useless for a laboratory whose job is varying it.

**Document-level relevance only** ("this query is answered by
`storage-tiering-review.md`"). Cheap to author and far too coarse: with a
two-document corpus, retrieving any chunk of the right document scores a
perfect Recall@1, so every configuration looks identical. It would measure
document routing, not retrieval.

**Character offsets into the source** (`chars 606-1081`). Chunker-independent
like a span, but brittle in a different way — editing a document by one
character invalidates every later item, and the offsets are unreadable, so
nobody can review the dataset by eye. The span is self-describing.

**An LLM judge for relevance labelling.** Would let the dataset grow
quickly, and makes the ground truth a model output. The point of ground
truth is that it is not.

## Revisit when

- Phase 3's claim extraction lands. A claim ID is stable across chunkings
  in the way a chunk ID is not, and would let expectations be expressed as
  "the answer must be supported by claim X" — strictly better than a text
  span, and only available once claims exist.
- Phase 6's deterministic verifier lands, at which point faithfulness
  becomes measurable without a model in the loop, and the two deferred
  generation metrics should be implemented against it.
