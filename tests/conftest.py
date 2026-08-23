from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from core.config import get_settings
from storage.database.base import Base, get_engine, reset_engine_for_tests


@pytest.fixture
def tmp_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point Settings at an isolated temp DB/object-store root and reset
    the module-level caches so each test gets a clean environment."""

    db_path = tmp_path / "arip.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("OBJECT_STORE_ROOT", str(tmp_path / "objects"))
    monkeypatch.setenv("ARIP_ENV", "test")
    get_settings.cache_clear()
    reset_engine_for_tests()
    settings = get_settings()
    yield settings
    get_settings.cache_clear()
    reset_engine_for_tests()


@pytest.fixture
def db_session(tmp_settings) -> Iterator:
    engine = get_engine(tmp_settings)
    Base.metadata.create_all(engine)
    from sqlalchemy.orm import sessionmaker

    session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def offline_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Settings for a Phase 1 run with no network and no Docker.

    Every provider here is a real implementation of its interface, not a
    mock — see `docs/decisions/006-phase-1-stack.md`, decision 5. A test
    that passes against these is exercising the pipeline, just at lower
    retrieval quality than Voyage and a real model would give.
    """

    db_path = tmp_path / "arip.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("OBJECT_STORE_ROOT", str(tmp_path / "objects"))
    monkeypatch.setenv("INDEX_ROOT", str(tmp_path / "indexes"))
    monkeypatch.setenv("ARIP_ENV", "test")
    monkeypatch.setenv("VECTOR_STORE", "memory")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("RERANKER_PROVIDER", "none")
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    monkeypatch.setenv("VOYAGE_EMBEDDING_DIMENSION", "256")

    get_settings.cache_clear()
    reset_engine_for_tests()
    settings = get_settings()

    engine = get_engine(settings)
    Base.metadata.create_all(engine)

    from retrieval.sparse.bm25 import clear_cache

    clear_cache()
    yield settings
    clear_cache()
    get_settings.cache_clear()
    reset_engine_for_tests()
