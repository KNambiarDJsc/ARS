"""Cache interface.

Backs the fast-path cache lookup (5-20ms soft target, continue-on-miss
hard behavior) and, later, semantic/query-result/embedding caches. Redis is
optional for MVP; `InMemoryCache` is the Phase 0 default.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Cache(ABC):
    @abstractmethod
    async def get(self, key: str) -> Any | None: ...

    @abstractmethod
    async def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None: ...

    @abstractmethod
    async def delete(self, key: str) -> None: ...
