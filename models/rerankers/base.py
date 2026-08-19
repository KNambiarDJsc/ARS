"""Reranker interface.

Rerankers score (query, candidate) pairs for a shortlist only — never the
full corpus (see RERANKING pipeline: fusion top-30 -> rerank -> top-10).
Initial implementation is CrossEncoderReranker (Phase 1+); the interface
must also accommodate future late-interaction / ColBERT-style /
multi-vector rerankers without callers changing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.schemas.evidence import EvidenceCandidate


class Reranker(ABC):
    name: str

    @abstractmethod
    async def rerank(
        self, query: str, candidates: list[EvidenceCandidate], top_k: int
    ) -> list[EvidenceCandidate]:
        """Return up to `top_k` candidates re-scored and re-ordered by
        relevance to `query`."""
