"""Tests for the final response contract.

The invariant worth pinning before any generator exists: a substantive
answer carries citations, and abstaining says why.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.schemas import (
    Citation,
    GroundedAnswer,
    LatencyBreakdown,
    RetrievalBranchSummary,
    RetrievalMethod,
)


def _citation(**overrides) -> Citation:
    defaults = dict(
        evidence_id="ev-1",
        chunk_id="chunk-1",
        document_id="doc-1",
        source_uri="file:///report.pdf",
        source_span="Revenue grew 12% year over year.",
        label="Source: file:///report.pdf, page 4",
        document_version="1",
        content_hash="abc123",
        page_start=4,
        retrieval_method=RetrievalMethod.HYBRID,
        retrieval_score=0.82,
        reranker_score=0.94,
    )
    defaults.update(overrides)
    return Citation(**defaults)


def _answer(**overrides) -> GroundedAnswer:
    defaults = dict(
        trace_id="trace-1",
        query="What was revenue growth?",
        answer="Revenue grew 12% year over year.",
        citations=(_citation(),),
        confidence=0.87,
        latency=LatencyBreakdown(total_ms=880.0),
    )
    defaults.update(overrides)
    return GroundedAnswer(**defaults)


def test_answer_with_citations_is_valid():
    answer = _answer()
    assert answer.citations[0].reranker_score == 0.94
    assert answer.cited_source_uris == ("file:///report.pdf",)


def test_uncited_answer_is_rejected():
    with pytest.raises(ValidationError, match="must carry at least one citation"):
        _answer(citations=())


def test_abstaining_without_citations_is_allowed():
    answer = _answer(
        answer="",
        citations=(),
        abstained=True,
        abstention_reason="no evidence met the required claim coverage",
        confidence=0.0,
    )
    assert answer.abstained is True


def test_abstention_must_give_a_reason():
    with pytest.raises(ValidationError, match="requires abstention_reason"):
        _answer(answer="", citations=(), abstained=True, confidence=0.0)


def test_cited_source_uris_dedupes_in_first_cited_order():
    answer = _answer(
        citations=(
            _citation(evidence_id="ev-1", source_uri="file:///b.pdf"),
            _citation(evidence_id="ev-2", source_uri="file:///a.pdf"),
            _citation(evidence_id="ev-3", source_uri="file:///b.pdf"),
        )
    )
    assert answer.cited_source_uris == ("file:///b.pdf", "file:///a.pdf")


def test_latency_breakdown_reports_only_components_that_ran():
    latency = LatencyBreakdown(
        embedding_ms=31.0,
        sparse_retrieval_ms=12.0,
        dense_retrieval_ms=48.0,
        fusion_ms=2.0,
        total_ms=880.0,
    )
    breakdown = latency.as_dict()
    assert breakdown == {
        "embedding_ms": 31.0,
        "sparse_retrieval_ms": 12.0,
        "dense_retrieval_ms": 48.0,
        "fusion_ms": 2.0,
    }
    assert "total_ms" not in breakdown
    assert "generation_ms" not in breakdown


def test_failed_branch_stays_visible_in_the_summary():
    summary = RetrievalBranchSummary(
        retrieval_method=RetrievalMethod.DENSE,
        candidate_count=0,
        latency_ms=150.0,
        succeeded=False,
        timed_out=True,
        error="deadline exceeded",
    )
    answer = _answer(retrieval_summary=(summary,))
    assert answer.retrieval_summary[0].timed_out is True
    assert answer.retrieval_summary[0].candidate_count == 0


def test_confidence_is_bounded():
    with pytest.raises(ValidationError):
        _answer(confidence=1.4)
