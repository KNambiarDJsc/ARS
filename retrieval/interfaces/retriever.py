"""Retriever interface.

Every retrieval branch (BM25, dense, hybrid, temporal, SQL, graph, wiki,
metadata, ...) implements this and must return `RetrievalResult` wrapping
`EvidenceCandidate`s — never a driver-specific result type — so fusion code
never special-cases a retrieval method (BOUNDARY 5 / EvidenceCandidate
normalization requirement in the skill).

Implementations must be deadline-aware: `retrieve` should respect
`deadline_ms` and return a `RetrievalResult(succeeded=False, timed_out=True)`
rather than raising, so a slow branch never silently becomes "no evidence"
nor blocks sibling branches running concurrently.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.schemas.enums import RetrievalMethod
from core.schemas.retrieval import RetrievalQuery, RetrievalResult


class Retriever(ABC):
    method: RetrievalMethod

    @abstractmethod
    async def retrieve(self, query: RetrievalQuery, deadline_ms: float) -> RetrievalResult:
        """Execute this retrieval branch within `deadline_ms` and return a
        normalized, trace-visible result (success or explicit failure)."""
