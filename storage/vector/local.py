"""Local vector store: exact cosine similarity, optionally file-backed.

This is not a mock. It computes the same similarity Qdrant computes and
returns the same ordering for the same vectors; what it lacks is a server,
HNSW approximation, and any ability to hold a corpus larger than RAM. For a
Phase 1 sample corpus none of those matter, and exact search is arguably
the better oracle for a test — an assertion that fails here has failed on
the retrieval logic, not on an ANN recall miss.

It persists to a JSON file because `arip ingest` and `arip query` are two
processes. A purely in-memory store would index a corpus and then find
nothing, which is the most confusing possible failure: everything reports
success and retrieval returns empty. Passing `path=None` gives the
process-local behaviour, which is what unit tests want.

Selected with `VECTOR_STORE=memory`. Never substituted for Qdrant
automatically — see `docs/decisions/006-phase-1-stack.md`, decision 5.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.exceptions import ARIPError
from storage.vector.base import VectorStore


@dataclass
class _Collection:
    dimension: int
    vectors: dict[str, list[float]] = field(default_factory=dict)
    payloads: dict[str, dict[str, Any]] = field(default_factory=dict)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def _matches(payload: dict[str, Any], filters: dict[str, Any]) -> bool:
    for key, expected in filters.items():
        actual = payload.get(key)
        if isinstance(expected, list | tuple | set):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


class LocalVectorStore(VectorStore):
    name = "local"

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._collections: dict[str, _Collection] = {}
        self._loaded = False

    # --- persistence ---

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self._path is None or not self._path.exists():
            return
        payload = json.loads(self._path.read_text(encoding="utf-8"))
        for name, body in payload.items():
            self._collections[name] = _Collection(
                dimension=body["dimension"],
                vectors={k: list(v) for k, v in body["vectors"].items()},
                payloads=dict(body["payloads"]),
            )

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            name: {
                "dimension": collection.dimension,
                "vectors": collection.vectors,
                "payloads": collection.payloads,
            }
            for name, collection in self._collections.items()
        }
        # Write-then-rename, so a crash mid-write cannot leave a truncated
        # file that loads as a silently smaller index.
        temporary = self._path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(self._path)

    # --- VectorStore ---

    async def ensure_collection(self, collection: str, dimension: int) -> None:
        self._load()
        existing = self._collections.get(collection)
        if existing is None:
            self._collections[collection] = _Collection(dimension=dimension)
            self._save()
            return
        if existing.dimension != dimension:
            raise ARIPError(
                f"collection {collection!r} exists at dimension {existing.dimension}, "
                f"refusing to reuse it at dimension {dimension}"
            )

    async def upsert(
        self,
        collection: str,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None:
        self._load()
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ARIPError(
                f"upsert length mismatch: {len(ids)} ids, {len(vectors)} vectors, "
                f"{len(payloads)} payloads"
            )
        target = self._collections.get(collection)
        if target is None:
            raise ARIPError(f"collection {collection!r} does not exist; call ensure_collection")

        for point_id, vector, payload in zip(ids, vectors, payloads, strict=True):
            if len(vector) != target.dimension:
                raise ARIPError(
                    f"vector for {point_id!r} has dimension {len(vector)}, "
                    f"collection {collection!r} expects {target.dimension}"
                )
            target.vectors[point_id] = list(vector)
            target.payloads[point_id] = dict(payload)

        self._save()

    async def search(
        self,
        collection: str,
        vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        self._load()
        target = self._collections.get(collection)
        if target is None:
            return []
        if len(vector) != target.dimension:
            raise ARIPError(
                f"query vector has dimension {len(vector)}, "
                f"collection {collection!r} expects {target.dimension}"
            )

        scored = [
            (point_id, _cosine(vector, stored), target.payloads[point_id])
            for point_id, stored in target.vectors.items()
            if not filters or _matches(target.payloads[point_id], filters)
        ]
        # Tie-break on id so identical scores produce a stable order —
        # otherwise a test asserting on rank becomes flaky on dict order.
        scored.sort(key=lambda row: (-row[1], row[0]))
        return scored[:top_k]

    async def count(self, collection: str) -> int:
        self._load()
        target = self._collections.get(collection)
        return 0 if target is None else len(target.vectors)


class InMemoryVectorStore(LocalVectorStore):
    """Process-local variant. Nothing is written to disk."""

    name = "memory"

    def __init__(self) -> None:
        super().__init__(path=None)
