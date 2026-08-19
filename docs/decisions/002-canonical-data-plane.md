# 002 — Canonical data plane: SQLite now, Postgres-clean, Qdrant for vectors

Status: Accepted (Phase 0)

## Decision

- `DATABASE_URL=sqlite:///./data/arip.db` for dev/test. SQLAlchemy models
  avoid SQLite-only types (JSON columns via SQLAlchemy's generic `JSON`
  type, no `TEXT`-as-JSON hacks) so switching `DATABASE_URL` to a Postgres
  DSN is a config change, not a model rewrite.
- Alembic migrations are generated from `Base.metadata` and applied via
  `alembic upgrade head`; `alembic/env.py` reads `DATABASE_URL` from
  `core.config.get_settings()` so app and migrations never drift.
- Qdrant runs as a Docker Compose service (`qdrant/qdrant:v1.18.2`, REST
  6333 / gRPC 6334) with a named volume. Postgres is included behind the
  `postgres` compose profile (`docker compose --profile postgres up`) for
  when the project moves off SQLite — not required for Phase 0/1.
- Only `Document`, `DocumentSection`, `Chunk`, `IndexGeneration` are
  modeled as ORM tables in Phase 0. Claims/Entities/Relationships/
  Conflicts/Evidence-Ledger tables are deferred to Phase 3/6 — creating
  them now, before the extraction/ledger code exists to populate them,
  would be exactly the "fake implementation for future features" the
  skill prohibits.

## Why

Markdown/wiki + this canonical store are the source of truth (per the
skill's non-negotiable architecture rules); Qdrant/BM25/graph/temporal
indexes are rebuildable projections. Keeping the dev loop dependency-free
(no Docker required to run `pytest`) matters because this sandbox has no
Docker CLI available — Phase 0/1 unit+integration tests must not require
Qdrant or Postgres to be running.

## Consequences

- Qdrant integration (Phase 1) is untested in *this* environment until
  Docker Desktop is available; the `VectorStore` interface + docker-compose
  service are in place so that work is unblocked elsewhere.
- Postgres migration path: re-point `DATABASE_URL`, regenerate/apply the
  same Alembic revisions against Postgres — no model changes expected
  given the type choices above.
