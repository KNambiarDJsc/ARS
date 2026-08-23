"""ContextOptimizer: dedupe, budget, ordering."""

from __future__ import annotations

from datetime import UTC, datetime

from core.schemas.common import Provenance
from core.schemas.enums import RetrievalMethod
from core.schemas.evidence import EvidenceItem
from retrieval.context.optimizer import optimize


def _item(item_id: str, content: str) -> EvidenceItem:
    return EvidenceItem(
        id=item_id,
        chunk_id=f"c-{item_id}",
        document_id="d1",
        source_uri="file:///doc.md",
        source_span="chars 0-10",
        content=content,
        score=1.0,
        retrieval_method=RetrievalMethod.HYBRID,
        provenance=Provenance(
            document_id="d1",
            source_uri="file:///doc.md",
            document_version="v1",
            content_hash="0" * 64,
            ingested_at=datetime.now(UTC),
        ),
    )


def test_near_duplicate_evidence_is_dropped() -> None:
    """Chunk overlap makes this the common case, not an edge case."""

    shared = "The p95 read latency is 118 ms, up from the 96 ms recorded in March."
    items = [
        _item("1", shared + " The regression is attributed to the tier lookup."),
        _item("2", shared),
        _item("3", "Monthly storage cost fell from 38,500 dollars to 24,200 dollars."),
    ]

    result = optimize(items, max_tokens=10_000)

    assert result.dropped_duplicates == 1
    assert {item.id for item in result.items} == {"1", "3"}


def test_budget_drops_whole_items_from_the_tail() -> None:
    items = [_item(str(i), f"Distinct sentence number {i} about tiering. " * 20) for i in range(10)]

    result = optimize(items, max_tokens=200)

    assert result.dropped_for_budget > 0
    # Nothing is truncated: every surviving item is intact.
    for item in result.items:
        assert item.content == next(i.content for i in items if i.id == item.id)


def test_one_oversized_item_is_still_admitted() -> None:
    """An empty packet guarantees an abstention; one big item does not."""

    result = optimize([_item("1", "word " * 5000)], max_tokens=10)

    assert len(result.items) == 1


def test_second_best_evidence_is_placed_last() -> None:
    items = [_item(str(i), f"Distinct content {i}.") for i in range(5)]

    result = optimize(items, max_tokens=10_000)
    order = [item.id for item in result.items]

    assert order[0] == "0"
    assert order[-1] == "1"


def test_short_lists_are_left_in_rank_order() -> None:
    items = [_item("0", "First."), _item("1", "Second.")]

    result = optimize(items, max_tokens=10_000)

    assert [item.id for item in result.items] == ["0", "1"]


def test_empty_input_is_not_an_error() -> None:
    result = optimize([], max_tokens=1000)

    assert result.items == ()
    assert result.token_count == 0
