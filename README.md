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

Copy `.env.example` to `.env` and fill in secrets before doing anything
beyond `arip health` — nothing beyond Phase 0 reads secrets yet, so this
isn't required until Phase 1.

## What works today (Phase 0)

- `arip health` — checks config + DB connectivity.
- `GET /api/v1/health` — `uvicorn apps.api.main:app --reload` (or `make api`).
- Full Pydantic domain schema set, SQLAlchemy models + Alembic migration,
  local object store, in-memory cache, structured logging, OpenTelemetry
  foundation, security primitives (path-traversal guard, tenant context).

Everything else (`arip ingest`, `arip query`, the retrieval fabric, the
Evidence Ledger, the Policy Engine, the controllers, the frontend) is
intentionally not implemented yet — see `docs/architecture.md` for the
phase-by-phase plan and `method.txt` for the full spec. Commands for
not-yet-built features fail loudly with a "not implemented until Phase N"
message rather than faking a result.

## Repo map

- `core/` — config, domain schemas, exceptions, security, provenance,
  telemetry. No business logic.
- `ingestion/`, `retrieval/`, `agents/`, `models/`, `storage/` — one
  package per architectural plane from `method.txt`; each holds interfaces
  now and concrete implementations as their phase lands.
- `apps/api/`, `apps/cli/` — FastAPI and Typer entrypoints.
- `docs/decisions/` — ADRs for every non-obvious/reversible call made
  during implementation.
- `docs/architecture.md` — living phase-status map.
- `evals/`, `evaluation/` — benchmark/experiment framework (Phase 2+).

Optional services (`docker-compose.yml`): Qdrant (`docker compose up -d
qdrant`) and Postgres (`docker compose --profile postgres up -d postgres`,
for when the project moves off SQLite). Neither is required for
`make dev`/`make test`.
