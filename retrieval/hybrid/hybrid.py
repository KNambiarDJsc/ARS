"""Hybrid retrieval: concurrent branches, fused by RRF.

`docs/retrieval-engineering.md` (retrieval rules): branches run
*concurrently*, each normalizes to `EvidenceCandidate`, and RRF is the
default fusion.

Concurrency is not a performance flourish here. Running BM25 and dense
sequentially makes total latency the sum of two budgets, so the deadline
either has to double or each branch gets half — and the branch that gets
cut is the one that would have found the answer. Running them together
means each gets the full budget and a slow branch degrades the result
rather than the request.

Every branch outcome survives into `branch_summaries`, including failures.
A timed-out branch that vanished from the trace is indistinguishable from a
branch that ran and found nothing, and those call for opposite fixes.
"""

from __future__ import annotations

import asyncio
import time

from core.config import Settings, get_settings
from core.schemas.answer import RetrievalBranchSummary
from core.schemas.enums import RetrievalMethod
from core.schemas.retrieval import RetrievalQuery, RetrievalResult
from retrieval.fusion.rrf import reciprocal_rank_fusion
from retrieval.interfaces.retriever import Retriever


class HybridRetriever(Retriever):
    method = RetrievalMethod.HYBRID

    def __init__(
        self,
        branches: list[Retriever],
        settings: Settings | None = None,
    ) -> None:
        if not branches:
            raise ValueError("HybridRetriever needs at least one branch")
        self._branches = branches
        self._settings = settings or get_settings()
        self.last_branch_results: tuple[RetrievalResult, ...] = ()
        # Fusion is timed on its own. Reporting the whole hybrid duration
        # as "fusion" would attribute the slowest branch's latency to the
        # cheapest stage, and send anyone optimizing the trace to the wrong
        # place entirely.
        self.last_fusion_ms: float = 0.0

    async def retrieve(self, query: RetrievalQuery, deadline_ms: float) -> RetrievalResult:
        started = time.perf_counter()

        # `return_exceptions=True` because a branch that raises instead of
        # returning a failed result must not cancel its siblings. The
        # Retriever contract says branches return failures; this is the
        # belt to that contract's braces.
        outcomes = await asyncio.gather(
            *(branch.retrieve(query, deadline_ms) for branch in self._branches),
            return_exceptions=True,
        )

        results: list[RetrievalResult] = []
        for branch, outcome in zip(self._branches, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                results.append(
                    RetrievalResult(
                        retrieval_method=branch.method,
                        candidates=(),
                        latency_ms=(time.perf_counter() - started) * 1000,
                        succeeded=False,
                        error=f"{type(outcome).__name__}: {outcome}",
                    )
                )
            else:
                results.append(outcome)

        self.last_branch_results = tuple(results)

        fusion_started = time.perf_counter()
        fused = reciprocal_rank_fusion(
            results, top_k=self._settings.fusion_top_k, k=self._settings.rrf_k
        )
        self.last_fusion_ms = (time.perf_counter() - fusion_started) * 1000

        # The hybrid branch succeeds if any sub-branch did. Failing the
        # whole retrieval because one branch timed out would throw away
        # evidence that was actually found.
        any_succeeded = any(result.succeeded for result in results)
        errors = [result.error for result in results if result.error]

        return RetrievalResult(
            retrieval_method=self.method,
            candidates=fused,
            latency_ms=(time.perf_counter() - started) * 1000,
            succeeded=any_succeeded,
            timed_out=all(result.timed_out for result in results),
            error="; ".join(error for error in errors if error) or None,
        )

    def branch_summaries(self) -> tuple[RetrievalBranchSummary, ...]:
        """The per-branch record for the answer and the trace."""

        return tuple(
            RetrievalBranchSummary(
                retrieval_method=result.retrieval_method,
                candidate_count=len(result.candidates),
                latency_ms=result.latency_ms,
                succeeded=result.succeeded,
                timed_out=result.timed_out,
                top_score=result.candidates[0].score if result.candidates else None,
                error=result.error,
            )
            for result in self.last_branch_results
        )
