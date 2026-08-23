# ARIP architecture — implementation status

Canonical target architecture: `method.txt` (repo root). This document is
the living map from that spec to what actually exists in the repo, updated
at the end of every phase — read this first, then `method.txt` for the
full rationale behind any boundary.

## Layers (per method.txt)

1. Control plane — Query Normalizer, Risk Classifier, Answer Contract,
   Fast/Adaptive/Deep controllers, Policy Engine, Action Gate.
2. Canonical local data plane — Postgres/SQLite, Qdrant, KV/prefix cache,
   trace/metrics store, content-addressed files.
3. Parallel retrieval fabric — BM25, dense, temporal, SQL, graph,
   Markdown/wiki, fusion, reranking, context optimization.
4. Evidence/policy plane — Evidence Ledger, Evidence-Delta Engine,
   deterministic verifier, Policy/Permission Engine, Action Gate.
5. Grounded generation plane — Grounded Generator (EvidencePacket-only),
   Answer + Citations + Confidence + Trace.
6. Self-learning plane — learning ledger (trajectories + feedback), label
   extraction, policy registry, promotion gates, shadow/canary rollout.
   Observes the system and publishes versioned artifacts; never reaches
   into the request path. See `docs/self-learning.md`.

## Phase status

| Phase | Scope | Status |
|---|---|---|
| 0 | Foundation: repo, config, schemas, interfaces, DB, Docker Compose, logging, OTel, security primitives, tests, CLI/API skeletons | **Done** |
| 1 | Working baseline RAG (Docling → chunk → Voyage embed → Qdrant → BM25 → hybrid → rerank → context optimizer → LLM → cited answer + trace) | **Done** (offline path verified end to end; the networked providers are written but unexercised — see *Known environment constraints*) |
| 2 | Retrieval Laboratory (registries, experiment runner, benchmark datasets, metrics, Pareto reports) | **Done**; quality numbers are offline-stack only until the networked providers are wired |
| 3 | Knowledge Workspace (wiki compiler, entities, claims, relationships, conflicts, index generations) | Not started |
| 4 | Controller architecture (QueryNormalizer, RiskClassifier, AnswerContract, Fast/Adaptive/Deep controllers) | Not started |
| 5 | Policy Engine + Action Gate | Not started |
| 6 | Evidence Ledger | Not started |
| 7 | Evidence-Delta adaptive retrieval + stopping policy | Not started |
| 8 | Temporal + graph + conflict reasoning | Not started |
| 9 | Advanced retrieval research (ColBERT, SPLADE, proposition chunking, ...) — only if benchmarks justify it | Not started |
| 10 | Learned retrieval policy — label extraction, offline router, shadow/canary, promotion gates, rollback (learning Layers 3–5) | Not started; **schemas, tables, and boundary shipped in Phase 0** |
| 11 | Production hardening | Not started |
| 12 | Outcome optimization (learning Layer 6) — learn which answers actually reduce review time, reopen rates, and cost | Not started |

### Learning layers vs. phases

The self-learning loop (`docs/self-learning.md`) is cumulative, and its
first layer does **not** wait for Phase 10 — trajectories cannot be
backfilled, so capture starts with the first real query.

| Layer | Scope | Lands in |
|---|---|---|
| 1 — Telemetry and memory | Trajectory + feedback capture, failure taxonomy | **Done in Phase 1** — one trajectory per query, `SqlAlchemyTrajectoryStore` |
| 2 — Deterministic adaptation | Calibrated counts: cache TTL, timeout estimates, branch eligibility | Phase 7 |
| 3 — Supervised ranking/classification | Rankers and classifiers trained on extracted labels | Phase 10 |
| 4 — Contextual bandit routing | Bounded action-space routing with shadow-first exploration | Phase 10 |
| 5 — Index and chunking evolution | Competing chunkers/embeddings promoted on benchmark evidence | Phase 10 (uses Phase 2 lab) |
| 6 — Outcome optimization | Customer workflow outcomes as the reward | Phase 12 |

## What exists after Phase 2

### The Retrieval Laboratory (Phase 2)

`arip experiment run` runs a suite of configurations through the *real*
query pipeline and produces a comparison table, a Pareto frontier, a
failure-label breakdown, and the component versions that produced every
number. See `docs/phase-2-plan.md` and the committed report at
`docs/reports/baselines-sample-corpus.md`.

- **Registries**: `core/registry.py` (generic) and `evaluation/registries.py`
  (the five instances `method.txt` names). Populated eagerly at import, so
  an unknown-name error means the name is wrong rather than that nothing
  imported the registering module.
- **Datasets**: `evaluation/datasets/` — ground truth is a document plus a
  quoted span, never a chunk ID, so one dataset evaluates every chunker
  configuration (`docs/decisions/007-benchmark-ground-truth.md`).
- **Metrics**: `evaluation/metrics/` — Recall@5/10/20, MRR, NDCG@5/10,
  Hit Rate, context precision/recall, citation accuracy/completeness,
  abstention correctness, and p50/p95/p99 per component.
- **Failure taxonomy**: `evaluation/failure_analysis/` — deterministic
  labels only. A label that needed a judge would be as unreproducible as
  the judge.
- **Reports**: `evaluation/experiments/reports.py`, `pareto.py`. A run on
  offline providers is automatically captioned as not describing production
  quality.
- **Persistence**: `experiments` and `evaluation_results` tables. The
  configuration hash keys the first; every run appends to the second, so a
  regression stays visible.

### The vertical slice (Phase 1)

`arip ingest ./sample_data` then `arip query "..."` runs end to end and
returns an answer, citations with source spans and page numbers where the
format has them, both branches' retrieval scores, a per-component latency
breakdown, a trace ID, and a confidence — the Phase 1 definition of done
from `method.txt`, plus the Addendum A amendment (one `LearningTrajectory`
written per query).

- **Ingestion**: `ingestion/loaders/` (filesystem walk, unsupported files
  skipped and reported), `ingestion/parsers/` (`MarkdownParser` native,
  `DoclingParser` lazily imported for PDF/DOCX/HTML),
  `ingestion/normalization/` (parsed structure → `Document`/
  `DocumentSection`), `ingestion/chunking/recursive.py`
  (`RecursiveChunker`), `ingestion/pipeline.py` (the whole run, plus an
  `index_generations` row per run).
- **Retrieval**: `retrieval/sparse/` (BM25 over a persisted artifact — no
  index rebuild on the query path), `retrieval/dense/`,
  `retrieval/fusion/rrf.py`, `retrieval/hybrid/` (concurrent branches,
  every branch outcome preserved), `retrieval/reranking/stage.py`
  (shortlist only; a skip is recorded, never silent),
  `retrieval/context/` (evidence assembly + dedupe/budget/ordering).
- **Generation**: `agents/generation/` — `GroundedGenerator` (BOUNDARY 7:
  `EvidencePacket` in, nothing else), `citations.py` (markers resolved to
  full provenance; markers pointing at nothing are dropped and reported),
  `prompts.py`.
- **Pipeline**: `agents/baseline/` — `BaselineQueryPipeline` and the
  composition root. Named *baseline*, not *controller*: it chooses nothing,
  and Phase 4 replaces it.
- **Providers** (`models/`): Voyage embeddings + `rerank-2`, Anthropic and
  OpenAI-compatible LLMs, a local cross-encoder reranker, and a real
  offline counterpart for each — see
  `docs/decisions/006-phase-1-stack.md`.
- **Trace**: `core/telemetry/trace.py` — `TraceRecorder` passed *through*
  the pipeline so each stage records what it decided, not just how long it
  took. In memory for now; `arip trace <id>` lands in Phase 4.
- **Learning ledger**: `learning/ledger/sqlalchemy_store.py` — one
  trajectory per query, and a write that can never fail the request.
- **API**: `POST /api/v1/query`, `POST /api/v1/documents`,
  `GET /api/v1/health`.
- **CLI**: `arip health`, `arip ingest`, `arip index`, `arip query` all
  real. `evaluate`/`experiment`/`trace`/`wiki build` still raise a clear
  "not implemented until Phase N".

### The foundation (Phase 0)

- **Config**: `core/config/settings.py` — `pydantic-settings`-based,
  every env var from `.env.example` mapped to a typed field.
- **Domain schemas**: `core/schemas/` — immutable (`frozen=True`) Pydantic
  models for Document/DocumentSection/Chunk, EvidenceCandidate/
  EvidenceItem/EvidencePacket/EvidenceDelta/EvidenceState, Claim/Entity/
  Relationship/Conflict, RetrievalQuery/Result/Action, AnswerContract/
  QueryAnalysis/VerificationResult, PolicyDecision/ControllerDecision,
  TraceEvent/RetrievalTrace, Experiment/EvaluationResult/IndexGeneration,
  GroundedAnswer/Citation/RetrievalBranchSummary/LatencyBreakdown,
  LearningTrajectory/DecisionRecord/FeedbackEvent/TrainingLabel/
  LearnedPolicy/PolicyObjective/PolicyConstraints/PromotionGateResult/
  PromotionReport. All enums centralized in `core/schemas/enums.py`.
- **Self-learning boundary**: `learning/boundary.py` — the one module in
  the learning plane with real logic, because the learnable/immutable
  boundary must hold from the first trajectory ever written, not from
  Phase 10. `assert_learnable()` refuses any target outside
  `LearnedPolicyType`; `exploration_allowed()` refuses exploration on
  high/critical-risk traffic. Rules enforced by Pydantic validators rather
  than convention: a weak signal cannot become a STRONG label, a CANARY/
  ACTIVE policy cannot exist without a recorded approver, a CANARY cannot
  exist without a bounded traffic slice, and a SHADOW decision cannot carry
  observed outcomes. See `docs/decisions/005-self-learning-boundary.md`.
- **Interfaces (ABCs)**: `ingestion/chunking/base.py` (`Chunker`),
  `ingestion/parsers/base.py` (`DocumentParser`),
  `retrieval/interfaces/retriever.py` (`Retriever`),
  `models/embeddings/base.py` (`EmbeddingProvider`),
  `models/rerankers/base.py` (`Reranker`), `models/llm/base.py`
  (`LLMProvider`), `storage/object_store/base.py` (`ObjectStore`),
  `storage/cache/base.py` (`Cache`), `storage/vector/base.py`
  (`VectorStore`), `learning/ledger/base.py` (`TrajectoryStore`),
  `learning/labeling/base.py` (`LabelExtractor`),
  `learning/registry/base.py` (`PolicyRegistry`),
  `learning/promotion/base.py` (`PromotionGateEvaluator`).
- **Database**: SQLAlchemy models for `documents`, `document_sections`,
  `chunks`, `index_generations`, plus the learning ledger
  (`learning_trajectories`, `feedback_events`, `learned_policies`) in
  `storage/database/models.py`, and `storage/database/repositories.py` as
  the only translation layer between domain objects and rows. Four Alembic
  migrations (`1b5397990acf` initial, `ee87e931c74c` learning ledger,
  `67e7a5411b60` section offsets / `section_path` / `ingested_at`,
  `68fd3dc4d6fd` experiments + evaluation results), all applied and verified against SQLite in this environment.
- **Tests**: 197 unit + integration tests, all passing (`pytest -q`);
  `ruff check .`, `ruff format --check .` and `mypy` all clean.

## Explicitly deferred to their phase (not stubbed with fake logic)

- Alternative chunkers (Sentence/MarkdownAware/ParentChild/Proposition/...)
  — **Phase 9**, and only if the Phase 2 benchmark justifies one. The
  registry and the chunker-independent dataset now exist to judge them
  with; `docs/retrieval-engineering.md` forbids replacing a strategy
  without measuring the one it replaces.
- Answer-correctness and faithfulness metrics — **Phase 6**, against the
  deterministic verifier. An LLM judge would put non-determinism inside the
  measuring instrument (`docs/decisions/007-benchmark-ground-truth.md`).
- Agent and adaptive metrics (hop count, recovery rate, evidence gained per
  action/token/ms/$) and baselines B5-B8 — **Phases 4, 7, and 8**, when the
  machinery they measure exists.
- Wiki compiler, entity/claim/relationship extraction, conflict detection,
  graph tables — **Phase 3**.
- QueryNormalizer, RiskClassifier, AnswerContract construction logic,
  Fast/Adaptive/Deep controllers — **Phase 4**. Phase 1 normalization is
  whitespace-only and says so in the trace.
- `arip trace <id>` and trace persistence — **Phase 4**. Phase 1 keeps the
  trace in memory and prints it; the durable subset already lives in the
  learning trajectory (`docs/decisions/006-phase-1-stack.md`, decision 6).
- PolicyEngine, ActionGate — **Phase 5** (boundary rules pre-documented in
  `docs/decisions/003-policy-kernel-is-not-langgraph.md`).
- EvidenceLedger persistence, the deterministic verifier, and therefore
  `GroundedAnswer.verification` — **Phase 6**. Phase 1 confidence is a
  retrieval-strength heuristic capped at 0.9 for exactly this reason.
- EvidenceDelta engine wiring + stopping policy, and the
  `observed_evidence_delta`/`helped` fields on each `DecisionRecord` —
  **Phase 7**.
- Deterministic adaptation from calibrated counts (learning Layer 2) —
  **Phase 7**.
- TemporalRetriever, GraphRetriever, SQLRetriever, ConflictResolver,
  EntityResolver — **Phase 8**. `sample_data/` already contains a temporal
  supersession (the p95 figure moves from 96 ms to 118 ms) waiting for it.
- `LabelExtractor`/`PolicyRegistry`/`PromotionGateEvaluator`
  implementations, offline training, shadow/canary rollout — **Phase 10**
  (boundary rules pre-documented in
  `docs/decisions/005-self-learning-boundary.md`).
- Outcome instrumentation and outcome-optimized policies — **Phase 12**.
- Next.js frontend — after Phase 1 backend vertical slice works, per
  method.txt.

## Known environment constraints (this sandbox)

Phase 1 was built and verified on the **offline** provider path
(`VECTOR_STORE=memory`, `EMBEDDING_PROVIDER=hashing`,
`RERANKER_PROVIDER=none`, `LLM_PROVIDER=extractive`). Those are real
implementations, not mocks — see `docs/decisions/006-phase-1-stack.md`,
decision 5 — so the pipeline is genuinely exercised end to end. What is
*not* exercised here is the networked path:

- **Voyage embeddings and `rerank-2`**: written and typed, never called.
  No `VOYAGE_API_KEY` in this environment.
- **Anthropic / OpenAI-compatible generation**: same. No `LLM_API_KEY`.
- **Qdrant**: `QdrantVectorStore` is written but untested. Docker CLI is
  present (v28.4.0 as of 2026-08-23) but the Docker Desktop engine was not
  running. Start it, then `docker compose up -d qdrant`.
- **Docling**: declared in `pyproject.toml` and imported lazily, but not
  installed here (it pulls torch, a multi-gigabyte download). PDF/DOCX
  parsing and page-level provenance are therefore unverified. Markdown
  ingestion does not touch Docling and is fully verified.
- **A text-native PDF in `sample_data/`**: still missing, so the page
  provenance path has no test. See `docs/sample-corpus.md`.
- **No `make` binary** on this Windows box — the Makefile is still correct
  where `make` exists (Linux/macOS/WSL); everything was verified by running
  the underlying `uv`/`alembic`/`pytest` commands directly.

None of these block development, and the test suite passes without any of
them. All of them block a *production* Phase 1 run, and the first four
should be cleared before Phase 2 starts measuring retrieval quality —
benchmarking the hashing embedder would measure the wrong thing.
