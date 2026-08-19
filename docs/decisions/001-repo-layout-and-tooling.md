# 001 — Repo layout and Python tooling

Status: Accepted (Phase 0)

## Decision

- Build directly in this git repo's root (`ARS/`) rather than nesting a
  separate `adaptive-rag/` subdirectory as method.txt's literal repo-structure
  example shows. The repo was already initialized here; nesting would add a
  layer with no benefit. The reference PDFs stay at root as background docs.
- Package manager: **uv**, since it was already available in this
  environment and is significantly faster than pip/poetry for install and
  venv creation. Build backend: **hatchling** (simple, PEP 621-native).
- CLI framework: **Typer** (not in method.txt's explicit stack list, but
  required by the "Create arip CLI" deliverables). Typer builds on Click,
  gives typed arguments and `--help` for free, and composes cleanly with
  FastAPI's Pydantic-first style.
- Lint/format/type-check: **ruff** (lint + format, replaces black/isort/flake8)
  and **mypy**, both specified in method.txt CODING STANDARDS.
- Versions pinned against what was current as of 2026-08-19 (researched via
  web search, not assumed from training data): FastAPI 0.141.x, Pydantic
  2.13.x, SQLAlchemy 2.0.52 (2.1 still in beta — stayed on the 2.0 stable
  line), Alembic 1.18.x, qdrant-client 1.18.x, Qdrant server image
  `qdrant/qdrant:v1.18.2`.

## Why

Reversible, low-risk choices that unblock coding immediately, per the
skill's instruction to make reasonable reversible decisions rather than
stall on ambiguity. `make` is unavailable in this Windows sandbox
(no WSL/MSYS make on PATH), so Phase 0 was validated by running the
Makefile's underlying commands directly (`uv venv`, `uv pip install`,
`alembic upgrade head`, `pytest`, `ruff`, `mypy`) — the Makefile itself is
still the documented entrypoint for environments where `make` exists.

## Consequences

- `arip` console script is registered via `[project.scripts]` in
  `pyproject.toml` → `apps.cli.main:app`.
- Anyone on macOS/Linux/WSL gets a working `make dev && make test`. On bare
  Windows without make, run the two `uv` lines and `alembic upgrade head`
  manually (see README).
