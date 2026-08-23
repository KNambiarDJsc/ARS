# Phase 1 — working baseline RAG

**Status: complete on the offline provider path (2026-08-23).** The
networked adapters (Voyage, Anthropic, Qdrant, Docling) are written but
unexercised -- see `docs/HANDOFF.md` for exactly what that means and what
to do about it first.

Goal, in one sentence: **one document goes in, one cited answer comes out,
and every stage that produced it is visible.**

Phase 1 is not trying to retrieve well. It is trying to make retrieval
*measurable*, so Phase 2 has something to run experiments against. Quality
work that cannot be measured yet is out of scope by construction.

Canonical spec: `method.txt` STEP 6–24 and PHASE 1 DEFINITION OF DONE.
Stack decisions: `docs/decisions/006-phase-1-stack.md`.

## Build order

Each step lands with its tests. Nothing is stubbed with fake logic; a
capability either works or reports that it does not (`method.txt`, FINAL
ENGINEERING PRINCIPLE).

| STEP | Deliverable | Lands in |
|---|---|---|
| 6 | Qdrant integration behind `VectorStore` + in-memory counterpart | `storage/vector/qdrant_store.py`, `storage/vector/local.py` |
| 7 | Voyage embedding adapters + offline hashing provider | `models/embeddings/voyage.py`, `models/embeddings/hashing.py` |
| 8 | Docling ingestion pipeline + native Markdown parser | `ingestion/parsers/`, `ingestion/loaders/` |
| 9 | Structured document representation (Document/Section/Chunk persisted) | `ingestion/normalization/`, `storage/database/` |
| 10 | `RecursiveChunker` | `ingestion/chunking/recursive.py` |
| 11 | BM25 retriever over a persisted sparse index | `retrieval/sparse/` |
| 12 | `DenseRetriever` | `retrieval/dense/` |
| 13 | `HybridRetriever` with RRF | `retrieval/fusion/rrf.py`, `retrieval/hybrid/` |
| 14 | `Reranker` interface + `CrossEncoderReranker`, `VoyageReranker` | `retrieval/reranking/`, `models/rerankers/` |
| 15 | `EvidenceItem` / `EvidencePacket` assembly | `retrieval/context/evidence.py` |
| 16 | `ContextOptimizer` (dedupe, order, token budget) | `retrieval/context/optimizer.py` |
| 17 | `LLMProvider` adapters (Anthropic, OpenAI-compatible, extractive) | `models/llm/` |
| 18 | Grounded generation — EvidencePacket in, cited answer out | `agents/generation/` |
| 19 | Provenance-aware citations parsed back into `Citation` objects | `agents/generation/citations.py` |
| 20 | Trace system — `TraceRecorder`, in-memory `RetrievalTrace` | `core/telemetry/trace.py` |
| 21 | `arip ingest`, `arip index`, `arip query` | `apps/cli/main.py` |
| 22 | `POST /api/v1/query`, `POST /api/v1/documents` | `apps/api/` |
| 23 | Integration tests over `sample_data/` | `tests/integration/` |
| 24 | The full vertical slice, run end to end | — |

Plus the amendment from Addendum A, which is not optional and not last:

| — | One `LearningTrajectory` written per query | `learning/ledger/sqlalchemy_store.py` |

## Ordering constraints that actually bind

- **Chunking (10) before any retrieval (11–13).** Both indexes are
  projections of chunks. Building a retriever against an ad-hoc text list
  and retrofitting provenance later is how citation offsets go wrong.
- **Evidence assembly (15) before generation (18).** BOUNDARY 7: the
  generator only ever sees an `EvidencePacket`. Writing generation first
  guarantees it grows a shortcut into raw retrieval results.
- **Trace (20) alongside every step, not after them.** A trace bolted on at
  step 20 records what the code *does*, whereas a trace written with each
  stage records what the stage *decided*. The second is the one Phase 7
  needs.
- **The trajectory writer lands with the query pipeline (21), not later.**
  Every query answered before it exists is a training example that cannot
  be recovered.

## Definition of done

From `method.txt`, verbatim in substance:

```bash
make dev
arip ingest ./sample_data
arip query "What is the main conclusion of the document?"
```

The answer must carry:

- [x] answer text
- [x] citations
- [x] source spans
- [x] source document
- [~] page number where available -- the field is carried end to end and
      populated by `DoclingParser`, but no PDF has been ingested yet, so it
      is `None` for the whole current corpus (Markdown has no pages)
- [x] retrieval results
- [x] retrieval scores
- [x] reranker scores
- [x] latency breakdown
- [x] trace ID
- [x] confidence

The trace must show:

```
QUERY → NORMALIZE → EMBEDDING → BM25 → DENSE → FUSION → RERANKING
      → CONTEXT OPTIMIZATION → GENERATION
```

And `make test` must pass. **144 passed.**

Added by Addendum A:

- [x] exactly one `LearningTrajectory` row per query, carrying the decision
      records, latency breakdown, cited source URIs, and component versions

## What Phase 1 deliberately does not do

Naming these keeps them from leaking in as half-implementations:

- No query normalization beyond whitespace and casing. `QueryNormalizer` is
  Phase 4; step 20's `NORMALIZE` trace event records the trivial version
  honestly rather than pretending to more.
- No risk classification, no answer contract, no controller selection.
  Phase 1 runs one fixed path. `LearningTrajectory.controller` records
  `fast_path` because that is what it is, not as a placeholder.
- No evidence delta, no stopping policy, no second hop. One retrieval
  round.
- No deterministic verifier. `GroundedAnswer.verification` stays `None`
  until Phase 6, and confidence is derived from retrieval and rerank scores
  with that limitation documented at the call site.
- No claims, entities, relationships, or conflicts. Phase 3.
- No policy engine or action gate. Phase 1 executes no tools beyond
  retrieval, so there is nothing yet to gate — and that is exactly why the
  gate must exist before anything else does (Phase 5).
- No learned policy anywhere in the request path. `LEARNING_MODE` stays
  `deterministic`.

## Environment prerequisites

| Need | For | Status on this box (2026-08-23) |
|---|---|---|
| `.env` with `VOYAGE_API_KEY` | real embeddings | **missing** — offline provider works without it |
| `.env` with `LLM_API_KEY` | real generation | **missing** — extractive provider works without it |
| Docker engine running | Qdrant dense retrieval | CLI v28.4.0 installed, engine **not running** |
| A small text-native PDF in `sample_data/` | page provenance | **missing** — see `docs/sample-corpus.md` |

None of these blocked development, and none block `make test`. All four
block a *production* Phase 1 run, and the first three should be cleared
before Phase 2 starts measuring retrieval quality.
