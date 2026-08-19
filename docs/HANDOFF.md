# Handoff — resume ARIP here

Written 2026-08-19, end of the Phase 0 build session. Read this first when
picking the project back up on a new device/session, then
`docs/architecture.md` (phase-by-phase status) and `method.txt` (the full
canonical spec this project is being built against).

## Where things stand

**Phase 0 (Foundation) is complete and verified.** `pytest -q` → 23/23
passing, `ruff check .` clean, `mypy core storage retrieval ingestion
agents models apps` clean, `alembic upgrade head` applies cleanly to a
fresh SQLite DB, `arip health` works end-to-end via the installed console
script, `GET /api/v1/health` works via FastAPI's `TestClient`.

**Phase 1 (working baseline RAG) has not been started.** Nothing beyond
Phase 0 is implemented — see the "explicitly deferred" list in
`docs/architecture.md`.

## How to resume on a fresh machine

```bash
git clone https://github.com/KNambiarDJsc/ARS.git
cd ARS
uv venv .venv
uv pip install -e ".[dev]" --python .venv
.venv/Scripts/python.exe -m alembic upgrade head   # .venv/bin/python on macOS/Linux
.venv/Scripts/python.exe -m pytest -q
```

All of that should pass with zero errors on a clean checkout — if it
doesn't, something in this handoff is stale; fix the drift before adding
new code. (`make dev && make test` is the same thing if `make` is
available — it wasn't in the sandbox this was built in, a plain Windows
box with no WSL/MSYS make on PATH, so everything was verified by running
the underlying `uv`/`alembic`/`pytest` commands directly instead.)

## Decisions already made (don't re-litigate — see `docs/decisions/` for
the full reasoning behind each)

- Repo root **is** the project root — no nested `adaptive-rag/` folder.
- Package manager `uv`, build backend `hatchling`, CLI framework `typer`.
- Versions were researched live (WebSearch) on 2026-08-19, not assumed:
  FastAPI 0.141.x, Pydantic 2.13.x, SQLAlchemy 2.0.52 (2.1 still beta),
  Alembic 1.18/1.19, qdrant-client 1.18/1.19, Qdrant server image
  `qdrant/qdrant:v1.18.2`. **Re-check current versions before Phase 1**
  if this handoff is more than a few weeks old — don't assume these are
  still current.
- SQLite for dev/test (`DATABASE_URL=sqlite:///./data/arip.db`), models
  written to be Postgres-clean (generic `JSON` columns, no SQLite-only
  types) so switching `DATABASE_URL` is a config change.
- LangGraph (Phase 4+) is orchestration/state-machine only. The Policy
  Kernel (`core/policies/`, Phase 5) is plain deterministic Python with no
  LangGraph/LLM dependency — this boundary is pre-documented in
  `docs/decisions/003-policy-kernel-is-not-langgraph.md` specifically so
  it doesn't get blurred once controller code starts getting written.
- User has opted to have Claude look up current framework docs/versions
  itself (WebSearch/WebFetch) before writing integration code against a
  new framework, rather than being asked each time — carry this forward.
- method.txt is the canonical source of truth over the four reference PDFs
  in the repo root (`Adaptive_Retrieval_Intelligence_Platform.pdf`,
  `final_local_adaptive_rag_product_blueprint.pdf`,
  `low_latency_verified_intelligence_architecture.pdf`,
  `Robust_Autonomous_Agentic_RAG_Blueprint.pdf`) — only consult those PDFs
  if method.txt has a gap.

## What Phase 1 needs (next up)

Per method.txt STEP 6–24 / PHASE 1 DEFINITION OF DONE:

1. Voyage AI embedding adapter (`models/embeddings/`) — `Voyage4Large`/
   `Voyage4`/`Voyage4Lite`, implementing the `EmbeddingProvider` interface
   already in place at `models/embeddings/base.py`. Needs a real
   `VOYAGE_API_KEY` to test against — get current Voyage API docs before
   writing this (don't assume the SDK shape from training data).
2. Qdrant adapter implementing `storage/vector/base.py`'s `VectorStore` —
   needs Docker running (`docker compose up -d qdrant`); untested in the
   sandbox this was built in since it has no Docker CLI.
3. Docling ingestion pipeline (`ingestion/loaders/`, `ingestion/parsers/`)
   — get current Docling docs before integrating.
4. `RecursiveChunker` implementing `ingestion/chunking/base.py`'s
   `Chunker`.
5. `BM25Retriever`, `DenseRetriever`, `HybridRetriever` (RRF fusion)
   implementing `retrieval/interfaces/retriever.py`'s `Retriever`.
6. `CrossEncoderReranker` implementing `models/rerankers/base.py`'s
   `Reranker`.
7. Context optimizer → `EvidencePacket` (schema already exists at
   `core/schemas/evidence.py`).
8. An `LLMProvider` adapter (`models/llm/`) — provider set via
   `LLM_PROVIDER`/`LLM_MODEL` in `.env`.
9. Wire `arip ingest <path>` and `arip query "..."` (currently stubs in
   `apps/cli/main.py`) to the above.
10. Trace events end-to-end: query → embedding → BM25 → dense → fusion →
    reranking → context optimization → generation (`core/schemas/trace.py`
    already defines `TraceEvent`/`RetrievalTrace`).

Definition of done for Phase 1 is copied verbatim in
`docs/architecture.md` / `method.txt` — re-read it before starting so the
CLI output shape (answer + citations + source spans + scores + latency
breakdown + trace ID + confidence) is right the first time.

## Everything important lives in the repo, not this chat

Task list, file contents, ADR reasoning — all committed. This doc is only
here to orient a new session quickly; it is not a substitute for reading
`docs/architecture.md` and `method.txt`.
