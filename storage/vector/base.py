"""VectorStore interface.

Qdrant is the networked implementation; `InMemoryVectorStore` is a real
cosine-similarity implementation of the same interface for tests and for
running without Docker (see `docs/decisions/006-phase-1-stack.md`).

Dense retrieval code depends on this interface only — it never imports
`qdrant_client` — so which store is in use is a configuration fact, not a
code fact.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class VectorStore(ABC):
    name: str

    @abstractmethod
    async def ensure_collection(self, collection: str, dimension: int) -> None:
        """Create `collection` if absent, sized for `dimension`.

        Must be idempotent, and must fail loudly if the collection exists
        at a *different* dimension: silently searching a 1024-dim query
        against a 512-dim index returns plausible nonsense, which is worse
        than an error.
        """

    @abstractmethod
    async def upsert(
        self,
        collection: str,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None: ...

    @abstractmethod
    async def search(
        self,
        collection: str,
        vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        """Return (id, score, payload) tuples, best first.

        `filters` is a flat mapping of payload field to required value; a
        list value means "any of". Access-scope filtering is applied here
        rather than after the fact, so a tenant never spends its top_k
        budget on rows it may not see.
        """

    @abstractmethod
    async def count(self, collection: str) -> int:
        """Number of vectors in `collection`; 0 if it does not exist."""
