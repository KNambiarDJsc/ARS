.PHONY: dev test lint fmt migrate api cli docker-up docker-down clean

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
	$(PY) -m mypy core storage retrieval ingestion agents models apps

fmt:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

migrate:
	$(PY) -m alembic upgrade head

api:
	$(PY) -m uvicorn apps.api.main:app --reload

cli:
	$(PY) -m apps.cli.main

docker-up:
	docker compose up -d qdrant

docker-down:
	docker compose down

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache .mypy_cache data/arip.db
