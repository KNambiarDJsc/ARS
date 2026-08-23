"""Context optimization: what actually reaches the model, and in what order.

Three jobs, in this order:

1. **Deduplicate.** Overlapping chunks from the same section, and the same
   passage found by two branches, arrive as separate candidates. Sending
   both spends budget twice for one fact and biases the model toward
   whichever fact happened to be chunked twice.
2. **Budget.** Drop whole items from the tail rather than truncating them.
   A truncated evidence item is worse than an absent one: the model quotes
   it confidently, and the quote is a fragment whose ending was cut off
   mid-clause.
3. **Order.** Best evidence first *and* last. Position matters to every
   long-context model, and the middle of a long context is where facts go
   to be forgotten — so the strongest item leads, and the second strongest
   is placed at the end rather than buried.

What this deliberately does *not* do: rewrite, summarize, or merge evidence
text. Every item that reaches generation is verbatim source, because a
citation has to point at something that exists.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from core.schemas.evidence import EvidenceItem
from core.text import estimate_tokens

# Two items whose normalized text overlaps by more than this are treated as
# the same evidence. High enough that genuinely distinct passages survive,
# low enough to catch chunk-overlap duplicates.
_DUPLICATE_THRESHOLD = 0.85


@dataclass(frozen=True)
class OptimizedContext:
    items: tuple[EvidenceItem, ...]
    token_count: int
    dropped_duplicates: int
    dropped_for_budget: int

    @property
    def dropped(self) -> int:
        return self.dropped_duplicates + self.dropped_for_budget


def _shingles(text: str, size: int = 5) -> set[str]:
    words = text.lower().split()
    if len(words) < size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def _overlap(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    # Containment rather than Jaccard: a short chunk fully contained in a
    # long one is a duplicate, but Jaccard would score that pair low
    # because of the size difference and let both through.
    return len(left & right) / min(len(left), len(right))


def optimize(
    items: Sequence[EvidenceItem],
    *,
    max_tokens: int,
    max_items: int | None = None,
) -> OptimizedContext:
    kept: list[EvidenceItem] = []
    kept_shingles: list[set[str]] = []
    dropped_duplicates = 0

    for item in items:
        shingles = _shingles(item.content)
        if any(_overlap(shingles, existing) >= _DUPLICATE_THRESHOLD for existing in kept_shingles):
            dropped_duplicates += 1
            continue
        kept.append(item)
        kept_shingles.append(shingles)

    budgeted: list[EvidenceItem] = []
    used = 0
    dropped_for_budget = 0

    for item in kept:
        if max_items is not None and len(budgeted) >= max_items:
            dropped_for_budget += 1
            continue
        cost = estimate_tokens(item.content)
        if used + cost > max_tokens and budgeted:
            dropped_for_budget += 1
            continue
        # The first item is admitted even if it alone exceeds the budget:
        # an empty packet guarantees an abstention, and one oversized piece
        # of evidence at least gives the verifier something to check.
        budgeted.append(item)
        used += cost

    return OptimizedContext(
        items=_order(budgeted),
        token_count=used,
        dropped_duplicates=dropped_duplicates,
        dropped_for_budget=dropped_for_budget,
    )


def _order(items: list[EvidenceItem]) -> tuple[EvidenceItem, ...]:
    """Strongest first, second-strongest last, the rest between.

    A deliberate response to position bias in long contexts. With fewer
    than three items there is no middle to protect, so order is left alone.
    """

    if len(items) < 3:
        return tuple(items)
    return (items[0], *items[2:], items[1])
