from __future__ import annotations

import pytest

from storage.cache import InMemoryCache


@pytest.mark.asyncio
async def test_set_get_roundtrip():
    cache = InMemoryCache()
    await cache.set("k", {"v": 1})
    assert await cache.get("k") == {"v": 1}


@pytest.mark.asyncio
async def test_missing_key_returns_none():
    cache = InMemoryCache()
    assert await cache.get("missing") is None


@pytest.mark.asyncio
async def test_ttl_expiry(monkeypatch):
    cache = InMemoryCache()
    clock = {"t": 0.0}
    monkeypatch.setattr("time.monotonic", lambda: clock["t"])

    await cache.set("k", "v", ttl_seconds=10)
    clock["t"] = 5.0
    assert await cache.get("k") == "v"
    clock["t"] = 11.0
    assert await cache.get("k") is None


@pytest.mark.asyncio
async def test_delete():
    cache = InMemoryCache()
    await cache.set("k", "v")
    await cache.delete("k")
    assert await cache.get("k") is None
