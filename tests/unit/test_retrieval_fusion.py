"""RRF fusion and the hybrid branch's failure handling."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from core.schemas.common import AccessScope, Provenance
from core.schemas.enums import RetrievalMethod
from core.schemas.evidence import EvidenceCandidate
from core.schemas.retrieval import RetrievalQuery, RetrievalResult
from retrieval.fusion.rrf import branch_contributions, reciprocal_rank_fusion
from retrieval.hybrid.hybrid import HybridRetriever
from retrieval.interfaces.retriever import Retriever

ACCESS = AccessScope(tenant_id="t1")


def _candidate(chunk_id: str, score: float, method: RetrievalMethod) -> EvidenceCandidate:
    return EvidenceCandidate(
        chunk_id=chunk_id,
        document_id="d1",
        content=f"content of {chunk_id}",
        score=score,
        retrieval_method=method,
        provenance=Provenance(
            document_id="d1",
            source_uri="file:///doc.md",
            document_version="v1",
            content_hash="0" * 64,
            ingested_at=datetime.now(UTC),
        ),
    )


def _result(method: RetrievalMethod, ids: list[str], **kwargs) -> RetrievalResult:
    return RetrievalResult(
        retrieval_method=method,
        candidates=tuple(
            _candidate(chunk_id, 1.0 / (rank + 1), method) for rank, chunk_id in enumerate(ids)
        ),
        latency_ms=1.0,
        **kwargs,
    )


def test_agreement_between_branches_beats_a_single_top_hit() -> None:
    """The reason concurrent branches are worth running at all."""

    bm25 = _result(RetrievalMethod.BM25, ["a", "b", "c"])
    dense = _result(RetrievalMethod.DENSE, ["b", "d", "e"])

    fused = reciprocal_rank_fusion([bm25, dense], top_k=5)

    # `b` is second in both; `a` is first in one and absent from the other.
    assert fused[0].chunk_id == "b"


def test_fused_candidates_are_marked_hybrid() -> None:
    fused = reciprocal_rank_fusion([_result(RetrievalMethod.BM25, ["a"])], top_k=5)

    assert fused[0].retrieval_method is RetrievalMethod.HYBRID


def test_failed_branches_contribute_nothing_but_do_not_break_fusion() -> None:
    good = _result(RetrievalMethod.BM25, ["a", "b"])
    failed = _result(RetrievalMethod.DENSE, ["x"], succeeded=False, error="boom")

    fused = reciprocal_rank_fusion([good, failed], top_k=5)

    assert [candidate.chunk_id for candidate in fused] == ["a", "b"]


def test_ranking_ignores_incomparable_raw_scores() -> None:
    """BM25 scores and cosine similarities are not on one scale.

    A branch reporting huge numbers must not outrank one reporting small
    ones — only rank position counts.
    """

    big = RetrievalResult(
        retrieval_method=RetrievalMethod.BM25,
        candidates=(_candidate("loser", 9999.0, RetrievalMethod.BM25),),
        latency_ms=1.0,
    )
    small = RetrievalResult(
        retrieval_method=RetrievalMethod.DENSE,
        candidates=(
            _candidate("winner", 0.02, RetrievalMethod.DENSE),
            _candidate("loser", 0.01, RetrievalMethod.DENSE),
        ),
        latency_ms=1.0,
    )

    fused = reciprocal_rank_fusion([big, small], top_k=5)

    # "loser" is rank 1 in one branch and rank 2 in the other; "winner" is
    # rank 1 in one. RRF puts the doubly-ranked one first regardless of the
    # 9999 vs 0.02 difference in raw score.
    assert fused[0].chunk_id == "loser"


def test_branch_contributions_preserve_pre_fusion_scores() -> None:
    contributions = branch_contributions([_result(RetrievalMethod.BM25, ["a", "b"])])

    assert contributions["bm25"] == [
        ("a", 1, pytest.approx(1.0)),
        ("b", 2, pytest.approx(0.5)),
    ]


class _RaisingRetriever(Retriever):
    method = RetrievalMethod.DENSE

    async def retrieve(self, query: RetrievalQuery, deadline_ms: float) -> RetrievalResult:
        raise RuntimeError("vector store exploded")


class _StaticRetriever(Retriever):
    method = RetrievalMethod.BM25

    async def retrieve(self, query: RetrievalQuery, deadline_ms: float) -> RetrievalResult:
        return _result(RetrievalMethod.BM25, ["a", "b"])


async def test_a_raising_branch_does_not_cancel_its_sibling() -> None:
    hybrid = HybridRetriever([_StaticRetriever(), _RaisingRetriever()])

    result = await hybrid.retrieve(RetrievalQuery(text="q", access=ACCESS), deadline_ms=1000)

    assert result.succeeded
    assert [candidate.chunk_id for candidate in result.candidates] == ["a", "b"]


async def test_branch_failure_stays_visible_in_the_summary() -> None:
    hybrid = HybridRetriever([_StaticRetriever(), _RaisingRetriever()])
    await hybrid.retrieve(RetrievalQuery(text="q", access=ACCESS), deadline_ms=1000)

    summaries = {s.retrieval_method: s for s in hybrid.branch_summaries()}

    # "found nothing" and "blew up" must not look the same in a trace.
    assert summaries[RetrievalMethod.DENSE].succeeded is False
    assert "exploded" in (summaries[RetrievalMethod.DENSE].error or "")
    assert summaries[RetrievalMethod.BM25].succeeded is True


async def test_fusion_latency_excludes_branch_latency() -> None:
    hybrid = HybridRetriever([_StaticRetriever()])
    result = await hybrid.retrieve(RetrievalQuery(text="q", access=ACCESS), deadline_ms=1000)

    assert hybrid.last_fusion_ms <= result.latency_ms
