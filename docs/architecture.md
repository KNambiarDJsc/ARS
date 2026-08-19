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

## Phase status

| Phase | Scope | Status |
|---|---|---|
| 0 | Foundation: repo, config, schemas, interfaces, DB, Docker Compose, logging, OTel, security primitives, tests, CLI/API skeletons | **Done** |
| 1 | Working baseline RAG (Docling → chunk → Voyage embed → Qdrant → BM25 → hybrid → rerank → context optimizer → LLM → cited answer + trace) | Not started |
| 2 | Retrieval Laboratory (registries, experiment runner, benchmark datasets, metrics, Pareto reports) | Not started |
| 3 | Knowledge Workspace (wiki compiler, entities, claims, relationships, conflicts, index generations) | Not started |
| 4 | Controller architecture (QueryNormalizer, RiskClassifier, AnswerContract, Fast/Adaptive/Deep controllers) | Not started |
| 5 | Policy Engine + Action Gate | Not started |
| 6 | Evidence Ledger | Not started |
| 7 | Evidence-Delta adaptive retrieval + stopping policy | Not started |
| 8 | Temporal + graph + conflict reasoning | Not started |
| 9 | Advanced retrieval research (ColBERT, SPLADE, proposition chunking, ...) — only if benchmarks justify it | Not started |
| 10 | Learned retrieval policy | Not started |
| 11 | Production hardening | Not started |

## What exists after Phase 0

- **Config**: `core/config/settings.py` — `pydantic-settings`-based,
  every env var from `.env.example` mapped to a typed field.
- **Domain schemas**: `core/schemas/` — immutable (`frozen=True`) Pydantic
  models for Document/DocumentSection/Chunk, EvidenceCandidate/
  EvidenceItem/EvidencePacket/EvidenceDelta/EvidenceState, Claim/Entity/
  Relationship/Conflict, RetrievalQuery/Result/Action, AnswerContract/
  QueryAnalysis/VerificationResult, PolicyDecision/ControllerDecision,
  TraceEvent/RetrievalTrace, Experiment/EvaluationResult/IndexGeneration.
  All enums centralized in `core/schemas/enums.py`.
- **Interfaces (ABCs, no business logic)**: `ingestion/chunking/base.py`
  (`Chunker`), `retrieval/interfaces/retriever.py` (`Retriever`),
  `models/embeddings/base.py` (`EmbeddingProvider`),
  `models/rerankers/base.py` (`Reranker`), `models/llm/base.py`
  (`LLMProvider`), `storage/object_store/base.py` (`ObjectStore`),
  `storage/cache/base.py` (`Cache`), `storage/vector/base.py`
  (`VectorStore`).
- **Concrete Phase 0 implementations** (deliberately minimal — everything
  else above is interface-only until its phase): `LocalFileSystemObjectStore`
  (content-addressed, path-traversal-safe), `InMemoryCache`.
- **Database**: SQLAlchemy models for `documents`, `document_sections`,
  `chunks`, `index_generations` (`storage/database/models.py`), one Alembic
  migration (`alembic/versions/1b5397990acf_*.py`), applied and verified
  against SQLite in this environment.
- **API**: FastAPI app (`apps/api/main.py`) with `/api/v1/health` only.
- **CLI**: `arip health` fully working; `ingest`/`index`/`query`/
  `evaluate`/`experiment run`/`experiment compare`/`trace`/`wiki build`
  registered but raise a clear "not implemented until Phase N" error
  rather than faking a result.
- **Tests**: 23 unit + integration tests, all passing (`pytest -q`);
  `ruff check .` and `mypy` both clean.

## Explicitly deferred to their phase (not stubbed with fake logic)

- Docling parsing, chunkers (Recursive/Sentence/MarkdownAware/...),
  Voyage embedding adapters, BM25/Dense/Hybrid retrievers, reranker impl,
  Grounded Generator, LLM provider adapters — **Phase 1**.
- Chunking/Embedding/Retriever/Reranker/Controller registries, experiment
  runner, benchmark datasets/metrics — **Phase 2**.
- Wiki compiler, entity/claim/relationship extraction, conflict detection,
  graph tables — **Phase 3**.
- QueryNormalizer, RiskClassifier, AnswerContract construction logic,
  Fast/Adaptive/Deep controllers — **Phase 4**.
- PolicyEngine, ActionGate — **Phase 5** (boundary rules pre-documented in
  `docs/decisions/003-policy-kernel-is-not-langgraph.md`).
- EvidenceLedger persistence — **Phase 6**.
- EvidenceDelta engine wiring + stopping policy — **Phase 7**.
- TemporalRetriever, GraphRetriever, SQLRetriever, ConflictResolver,
  EntityResolver — **Phase 8**.
- Next.js frontend — after Phase 1 backend vertical slice works, per
  method.txt.

## Known environment constraints (this sandbox)

- No Docker CLI available here, so Qdrant/Postgres containers are defined
  (`docker-compose.yml`) but untested in this environment. Phase 0/1 test
  suites are designed to never require them.
- No `make` binary on this Windows box — Phase 0 was validated by running
  the Makefile's underlying `uv`/`alembic`/`pytest` commands directly. The
  Makefile is still correct for environments where `make` exists (Linux/
  macOS/WSL).
