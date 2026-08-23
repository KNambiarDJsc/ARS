"""Retrieval metrics, defined over satisfied expectations.

Every metric here rests on one predicate: does retrieved item *i* satisfy
expectation *e* (`Expectation.satisfied_by` — right document, contains the
span). Nothing looks at chunk IDs, which is what makes these numbers
comparable across chunker configurations. See ADR 007.

A note on what each metric is actually for, because reporting all of them
and reading none is the usual outcome:

- **Recall@k** — did we retrieve the evidence at all? The ceiling on every
  downstream metric: evidence never retrieved cannot be reranked into
  place, cited, or verified.
- **MRR** — how far down the list was the first useful item? The metric
  reranking is supposed to move.
- **NDCG@k** — did the *ordering* respect relevance grades? Distinguishes a
  run that put the answer first from one that put supporting context first,
  which Recall cannot.
- **Hit Rate** — did anything useful come back at all? Crude, but it is the
  metric that catches a broken configuration immediately.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from evaluation.datasets.schema import DatasetItem, Expectation


@dataclass(frozen=True)
class RetrievedItem:
    """The part of a retrieval result these metrics need.

    Deliberately not `EvidenceCandidate` or `EvidenceItem`: metrics should
    be computable over anything that can name a source and quote text,
    including a stored experiment result being re-scored later.
    """

    source_uri: str
    content: str
    rank: int


def matched_grades(item: DatasetItem, retrieved: Sequence[RetrievedItem], k: int) -> dict[int, int]:
    """Best relevance grade found at each rank within the top `k`.

    An item satisfying two expectations counts at the higher grade — it is
    one retrieved passage, not two.
    """

    grades: dict[int, int] = {}
    for result in retrieved[:k]:
        best = 0
        for expectation in item.expectations:
            if expectation.satisfied_by(result.source_uri, result.content):
                best = max(best, expectation.relevance)
        if best:
            grades[result.rank] = best
    return grades


def satisfied_expectations(
    item: DatasetItem, retrieved: Sequence[RetrievedItem], k: int
) -> set[int]:
    """Indices of expectations satisfied by anything in the top `k`."""

    found: set[int] = set()
    for index, expectation in enumerate(item.expectations):
        if any(
            expectation.satisfied_by(result.source_uri, result.content) for result in retrieved[:k]
        ):
            found.add(index)
    return found


def recall_at_k(item: DatasetItem, retrieved: Sequence[RetrievedItem], k: int) -> float:
    """Fraction of this item's expectations found in the top `k`."""

    if not item.expectations:
        return 0.0
    return len(satisfied_expectations(item, retrieved, k)) / len(item.expectations)


def hit_rate(item: DatasetItem, retrieved: Sequence[RetrievedItem], k: int) -> float:
    return 1.0 if satisfied_expectations(item, retrieved, k) else 0.0


def reciprocal_rank(item: DatasetItem, retrieved: Sequence[RetrievedItem], k: int) -> float:
    grades = matched_grades(item, retrieved, k)
    return 1.0 / min(grades) if grades else 0.0


def ndcg_at_k(item: DatasetItem, retrieved: Sequence[RetrievedItem], k: int) -> float:
    """Normalized discounted cumulative gain with graded relevance.

    Standard `(2^rel - 1) / log2(rank + 1)` gain, normalized by the ideal
    ordering of *this item's* expectations. Returns 0.0 when the item has
    no positive-relevance expectations, rather than 1.0 — a system that
    retrieves nothing for an unanswerable query should not be credited with
    perfect ranking.
    """

    grades = matched_grades(item, retrieved, k)
    dcg = sum((2**grade - 1) / math.log2(rank + 1) for rank, grade in grades.items())

    ideal = item.ideal_gains[:k]
    idcg = sum((2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def unsatisfiable(item: DatasetItem, corpus_texts: Sequence[str]) -> list[Expectation]:
    """Expectations no chunk in the corpus can satisfy.

    The failure mode ADR 007 accepts: a chunker that splits mid-span makes
    a correct retrieval unscoreable. Reported per run so a mangling config
    shows up as a warning rather than as a mysterious quality drop.
    """

    from evaluation.datasets.schema import normalize_for_match

    normalized = [normalize_for_match(text) for text in corpus_texts]
    return [
        expectation
        for expectation in item.expectations
        if not any(expectation.normalized_span in text for text in normalized)
    ]
