# ARIP — Adaptive Retrieval Intelligence Platform

Local-first, evidence-verified, bounded-agentic retrieval system. See
`method.txt` for the canonical architecture spec and `docs/architecture.md`
for the implementation-status summary (what's built vs. what's stubbed,
per phase).

## Quickstart

With `make` (Linux/macOS/WSL):

```bash
make dev    # uv venv + uv pip install -e ".[dev]" + alembic upgrade head
make test   # pytest
```

Without `make` (e.g. plain Windows):

```bash
uv venv .venv
uv pip install -e ".[dev]" --python .venv
.venv/Scripts/python.exe -m alembic upgrade head   # .venv/bin/python on macOS/Linux
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/arip.exe health                       # or: python -m apps.cli.main health
```

Copy `.env.example` to `.env` and fill in secrets before pointing ARIP at
real providers. To run the whole pipeline with no keys, no network, and no
Docker:

```bash
export VECTOR_STORE=memory EMBEDDING_PROVIDER=hashing        RERANKER_PROVIDER=none LLM_PROVIDER=extractive

arip ingest ./sample_data
arip query "What is the main conclusion of the document?"
```

Those four are real implementations of their interfaces with genuinely
worse retrieval quality, not mocks pretending to be the real thing. See
`docs/decisions/006-phase-1-stack.md`. Nothing is ever substituted
automatically: ask for Voyage without a key and ingestion fails loudly,
because an index built with the wrong embedder is indistinguishable from a
correct one until someone measures it.

## What works today (Phases 0-2)

The full vertical slice: **a document goes in, a cited answer comes out,
and every stage that produced it is visible.**

- `arip ingest <path>` -- parse (Docling for PDF/DOCX/HTML, a native
  parser for Markdown) into chunks, then embed into the vector index and
  build the BM25 index.
- `arip query "..."` -- BM25 and dense retrieval concurrently, RRF fusion,
  reranking, context optimization, grounded generation. Returns the
  answer, citations with source spans and page numbers, both branches'
  scores, a per-component latency breakdown, a trace ID, and a confidence.
- `POST /api/v1/query`, `POST /api/v1/documents`, `GET /api/v1/health`.
- `arip health` -- checks config and DB connectivity.
- One `LearningTrajectory` written per query. Nothing learns from them yet
  (Phase 10 owns that), but trajectories cannot be backfilled, so the
  record exists before the first real query does.

Three behaviours worth knowing about, because each is deliberate:

- **Abstention is a normal outcome.** An answer with no citation to the
  retrieved evidence is recorded as an abstention, not as an answer.
- **A skipped stage stays visible.** Reranking that did not run is
  reported as skipped, never quietly replaced by fusion order.
- **Confidence is capped at 0.9.** No verifier has run yet (Phase 6), so
  the number is a retrieval-strength heuristic and must not read as
  certainty.

### Measuring it (Phase 2)

```bash
arip experiment run                # compare BM25 / dense / hybrid / +rerank
arip evaluate                      # score whatever is configured right now
arip experiment compare            # every stored result
```

Produces a comparison table, a Pareto frontier over quality/latency/cost,
a failure-label breakdown against the `method.txt` taxonomy, and the
component versions behind every number. A sample is committed at
`docs/reports/baselines-sample-corpus.md`.

Benchmark ground truth is a **quoted span**, not a chunk ID, so one dataset
evaluates every chunker configuration -- see
`docs/decisions/007-benchmark-ground-truth.md`. A report produced on the
offline providers captions itself as not describing production quality,
because it does not.

Everything else (the Evidence Ledger, the Policy Engine, the controllers,
conflict reasoning, the frontend) is intentionally not implemented yet -- see `docs/architecture.md` for the phase-by-phase
plan and `method.txt` for the full spec. Commands for not-yet-built
features fail loudly with a "not implemented until Phase N" message rather
than faking a result.

## Repo map

- `core/` — config, domain schemas, exceptions, security, provenance,
  telemetry. No business logic.
- `ingestion/`, `retrieval/`, `agents/`, `models/`, `storage/`,
  `learning/` — one package per architectural plane from `method.txt`;
  each holds interfaces now and concrete implementations as their phase
  lands.
- `apps/api/`, `apps/cli/` — FastAPI and Typer entrypoints.
- `docs/decisions/` — ADRs for every non-obvious/reversible call made
  during implementation.
- `docs/architecture.md` — living phase-status map.
- `docs/self-learning.md` — how ARS improves from its own traffic: what it
  may learn, what it may never learn, and the shadow → canary → rollback
  path in between.
- `docs/retrieval-engineering.md` — the standing rules for changing any
  retrieval, chunking, or fusion strategy.
- `evaluation/` — the Retrieval Laboratory: registries, datasets,
  metrics, experiment runner, reports.
- `sample_data/` -- the two-document corpus behind the Phase 1 definition
  of done; `docs/sample-corpus.md` explains what each document is for.

Optional services (`docker-compose.yml`): Qdrant (`docker compose up -d
qdrant`) and Postgres (`docker compose --profile postgres up -d postgres`,
for when the project moves off SQLite). Neither is required for
`make dev`/`make test`.
