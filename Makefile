.PHONY: dev test lint fmt migrate api cli slice bench docker-up docker-down clean

VENV := .venv
PY := $(VENV)/bin/python
PIP := uv pip

# Windows venvs use Scripts/ instead of bin/; auto-detect.
ifeq ($(OS),Windows_NT)
	PY := $(VENV)/Scripts/python.exe
endif

dev:
	uv venv $(VENV)
	uv pip install -e ".[dev]" --python $(VENV)
	$(PY) -m alembic upgrade head

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m mypy core storage retrieval ingestion agents learning models apps evaluation

fmt:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

migrate:
	$(PY) -m alembic upgrade head

api:
	$(PY) -m uvicorn apps.api.main:app --reload

# The Phase 1 definition-of-done run, on providers that need no key, no
# network, and no Docker. See docs/decisions/006-phase-1-stack.md.
slice: export VECTOR_STORE=memory
slice: export EMBEDDING_PROVIDER=hashing
slice: export RERANKER_PROVIDER=none
slice: export LLM_PROVIDER=extractive
slice:
	$(PY) -m apps.cli.main ingest ./sample_data
	$(PY) -m apps.cli.main query "What is the main conclusion of the document?"

# The B1-B4 baseline comparison, on the offline stack. Regenerates the
# committed report. Read the caption before quoting the numbers.
bench: export VECTOR_STORE=memory
bench: export EMBEDDING_PROVIDER=hashing
bench: export RERANKER_PROVIDER=none
bench: export LLM_PROVIDER=extractive
bench:
	$(PY) -m apps.cli.main experiment run --report docs/reports/baselines-sample-corpus.md

cli:
	$(PY) -m apps.cli.main

docker-up:
	docker compose up -d qdrant

docker-down:
	docker compose down

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache .mypy_cache data/arip.db data/indexes
