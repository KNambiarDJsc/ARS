"""Qdrant implementation of `VectorStore`.

The only module in the repo permitted to import `qdrant_client`. Dense
retrieval talks to the interface, so swapping Qdrant for something else is
one file and one config value.

Point IDs: Qdrant accepts unsigned integers or UUIDs, not arbitrary
strings. Chunk IDs are generated as deterministic UUID5s
(`core.provenance.ids`) specifically so they can be used verbatim here —
the alternative, hashing IDs into integers at the boundary, would make a
Qdrant payload unjoinable to the `chunks` table by eye during debugging.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from core.config import Settings
from core.exceptions import ARIPError, ProviderError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from qdrant_client import AsyncQdrantClient

from storage.vector.base import VectorStore


def _build_filter(filters: dict[str, Any]) -> Any:
    from qdrant_client import models

    conditions: list[Any] = []
    for key, expected in filters.items():
        if isinstance(expected, list | tuple | set):
            conditions.append(
                models.FieldCondition(key=key, match=models.MatchAny(any=list(expected)))
            )
        else:
            conditions.append(
                models.FieldCondition(key=key, match=models.MatchValue(value=expected))
            )
    return models.Filter(must=conditions)


class QdrantVectorStore(VectorStore):
    name = "qdrant"

    def __init__(self, settings: Settings, client: AsyncQdrantClient | None = None) -> None:
        self._settings = settings
        self._client = client

    def _get_client(self) -> AsyncQdrantClient:
        if self._client is None:
            from qdrant_client import AsyncQdrantClient

            self._client = AsyncQdrantClient(
                url=self._settings.qdrant_url,
                api_key=self._settings.qdrant_api_key,
            )
        return self._client

    async def ensure_collection(self, collection: str, dimension: int) -> None:
        from qdrant_client import models

        client = self._get_client()
        try:
            existing = await client.get_collection(collection)
        except Exception:
            existing = None

        if existing is not None:
            configured = existing.config.params.vectors
            current = getattr(configured, "size", None)
            if current is not None and current != dimension:
                raise ARIPError(
                    f"Qdrant collection {collection!r} exists at dimension {current}, "
                    f"refusing to reuse it at dimension {dimension}. Rebuild the index "
                    f"under a new collection name or drop this one deliberately."
                )
            return

        await client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )

    async def upsert(
        self,
        collection: str,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None:
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ARIPError(
                f"upsert length mismatch: {len(ids)} ids, {len(vectors)} vectors, "
                f"{len(payloads)} payloads"
            )
        if not ids:
            return

        from qdrant_client import models

        points = [
            models.PointStruct(id=point_id, vector=vector, payload=payload)
            for point_id, vector, payload in zip(ids, vectors, payloads, strict=True)
        ]
        try:
            await self._get_client().upsert(collection_name=collection, points=points, wait=True)
        except Exception as exc:
            raise ProviderError(f"Qdrant upsert into {collection!r} failed: {exc}") from exc

    async def search(
        self,
        collection: str,
        vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        try:
            response = await self._get_client().query_points(
                collection_name=collection,
                query=vector,
                limit=top_k,
                query_filter=_build_filter(filters) if filters else None,
                with_payload=True,
            )
        except Exception as exc:
            raise ProviderError(f"Qdrant search on {collection!r} failed: {exc}") from exc

        return [
            (str(point.id), float(point.score), point.payload or {}) for point in response.points
        ]

    async def count(self, collection: str) -> int:
        try:
            result = await self._get_client().count(collection_name=collection, exact=True)
        except Exception:
            # A missing collection is a legitimate zero, not an error — the
            # caller is usually asking "has anything been indexed yet?".
            return 0
        return int(result.count)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
