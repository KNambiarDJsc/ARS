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
