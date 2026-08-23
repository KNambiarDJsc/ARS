"""Retrieval, context, and system metrics, checked against hand-computed
values.

Metrics get their own tests because a wrong metric is worse than no metric:
it produces a number, the number gets compared, and a decision gets made on
it. Every expected value here was worked out by hand from the definition.
"""

from __future__ import annotations

import math

import pytest

from evaluation.datasets.schema import DatasetItem, Expectation
from evaluation.metrics import retrieval as rm
from evaluation.metrics import system as sm
from evaluation.metrics.retrieval import RetrievedItem


def _item(*grades: int) -> DatasetItem:
    return DatasetItem(
        id="t",
        query="q",
        expectations=tuple(
            Expectation(
                source_filename="doc.md",
                must_contain=f"marker number {index}",
                relevance=grade,
            )
            for index, grade in enumerate(grades)
        ),
    )


def _hit(index: int, rank: int) -> RetrievedItem:
    return RetrievedItem(
        source_uri="file:///corpus/doc.md",
        content=f"prose around marker number {index} and more prose",
        rank=rank,
    )


def _miss(rank: int) -> RetrievedItem:
    return RetrievedItem(source_uri="file:///corpus/doc.md", content="unrelated", rank=rank)


# --- the matching predicate everything rests on ---------------------------


def test_a_span_matches_across_a_line_break() -> None:
    """Markdown wraps lines; a chunk does not. Matching raw text would call
    a correct retrieval a miss for a reason unrelated to retrieval."""

    expectation = Expectation(
        source_filename="doc.md", must_contain="p95 read latency is now 118 ms"
    )

    assert expectation.satisfied_by(
        "file:///corpus/doc.md", "The p95 read latency\nis now 118 ms, up from 96 ms."
    )


def test_a_span_does_not_match_the_wrong_document() -> None:
    expectation = Expectation(source_filename="doc.md", must_contain="marker number 0")

    assert not expectation.satisfied_by("file:///corpus/other.md", "marker number 0")


# --- recall / hit rate / MRR ----------------------------------------------


def test_recall_counts_expectations_not_retrieved_items() -> None:
    item = _item(3, 2)
    retrieved = [_hit(0, 1), _hit(0, 2), _miss(3)]

    # Expectation 0 satisfied twice, expectation 1 never: 1 of 2.
    assert rm.recall_at_k(item, retrieved, 10) == pytest.approx(0.5)


def test_recall_respects_the_cutoff() -> None:
    item = _item(3)
    retrieved = [_miss(1), _miss(2), _miss(3), _hit(0, 4)]

    assert rm.recall_at_k(item, retrieved, 3) == 0.0
    assert rm.recall_at_k(item, retrieved, 4) == 1.0


def test_hit_rate_is_binary() -> None:
    item = _item(3, 3)

    assert rm.hit_rate(item, [_hit(0, 1)], 10) == 1.0
    assert rm.hit_rate(item, [_miss(1)], 10) == 0.0


def test_reciprocal_rank_is_the_first_useful_position() -> None:
    item = _item(3)

    assert rm.reciprocal_rank(item, [_miss(1), _miss(2), _hit(0, 3)], 10) == pytest.approx(1 / 3)
    assert rm.reciprocal_rank(item, [_miss(1)], 10) == 0.0


# --- NDCG -----------------------------------------------------------------


def test_perfect_ordering_scores_one() -> None:
    item = _item(3, 1)
    retrieved = [_hit(0, 1), _hit(1, 2)]

    assert rm.ndcg_at_k(item, retrieved, 10) == pytest.approx(1.0)


def test_inverted_ordering_scores_below_one() -> None:
    """The distinction Recall cannot make: same items, worse order."""

    item = _item(3, 1)
    inverted = [_hit(1, 1), _hit(0, 2)]

    assert rm.recall_at_k(item, inverted, 10) == 1.0
    assert rm.ndcg_at_k(item, inverted, 10) < 1.0


def test_ndcg_matches_the_hand_computed_value() -> None:
    item = _item(3, 1)
    # Grade 1 at rank 1, grade 3 at rank 2.
    retrieved = [_hit(1, 1), _hit(0, 2)]

    dcg = (2**1 - 1) / math.log2(2) + (2**3 - 1) / math.log2(3)
    idcg = (2**3 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)

    assert rm.ndcg_at_k(item, retrieved, 10) == pytest.approx(dcg / idcg)


def test_retrieving_nothing_scores_zero_not_one() -> None:
    """A system that returns nothing must not be credited with perfect
    ranking of the nothing it returned."""

    assert rm.ndcg_at_k(_item(3), [_miss(1)], 10) == 0.0


# --- the accepted failure mode from ADR 007 -------------------------------


def test_a_span_no_chunk_contains_is_reported_as_unsatisfiable() -> None:
    item = _item(3)
    mangled_corpus = ["marker number", "0 and more prose"]

    assert len(rm.unsatisfiable(item, mangled_corpus)) == 1


def test_a_span_the_corpus_contains_is_satisfiable() -> None:
    assert rm.unsatisfiable(_item(3), ["text with marker number 0 inside"]) == []


# --- percentiles ----------------------------------------------------------


def test_percentiles_are_nearest_rank() -> None:
    """An interpolated p95 reports a latency no request actually had."""

    values = [float(n) for n in range(1, 101)]

    assert sm.percentile(values, 50) == 50.0
    assert sm.percentile(values, 95) == 95.0
    assert sm.percentile(values, 99) == 99.0


def test_percentiles_of_nothing_are_zero_not_an_error() -> None:
    summary = sm.summarize([])

    assert summary.p95 == 0.0
    assert summary.sample_size == 0


def test_a_component_that_did_not_run_is_excluded_not_counted_as_zero() -> None:
    """Averaging a zero for a skipped reranker makes it look fast rather
    than absent."""

    breakdowns = [
        {"generation_ms": 10.0, "reranking_ms": 100.0},
        {"generation_ms": 20.0},
    ]

    summary = sm.summarize_breakdowns(breakdowns)

    assert summary["reranking_ms"].sample_size == 1
    assert summary["reranking_ms"].mean == 100.0
    assert summary["generation_ms"].sample_size == 2
