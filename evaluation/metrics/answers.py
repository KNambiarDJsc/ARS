"""Context, citation, and abstention metrics.

These measure what happened *after* retrieval — whether the useful evidence
survived the context budget, whether the citations point at the right
documents, and whether the system abstained when it should have.

Everything here is deterministic. `method.txt` also asks for Answer
Correctness and Faithfulness, and both are deferred rather than
approximated: they need a judge, the only available judge is an LLM, and a
benchmark whose numbers move when the judge model is updated cannot support
the promotion gates in `docs/self-learning.md`. See ADR 007, and
`evaluation/generation/base.py` for the interface Phase 6's deterministic
verifier will implement.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from core.schemas.answer import GroundedAnswer
from evaluation.datasets.schema import DatasetItem
from evaluation.metrics.retrieval import RetrievedItem, satisfied_expectations


@dataclass(frozen=True)
class ContextScores:
    precision: float
    recall: float


def context_scores(item: DatasetItem, packet_items: Sequence[RetrievedItem]) -> ContextScores:
    """How much of the final context was useful, and how much survived.

    Precision is the fraction of the packet that satisfies an expectation —
    low precision means the model paid attention tax on irrelevant text.
    Recall is the fraction of expectations that made it into the packet at
    all; it can only fall between retrieval and here, and where it falls is
    the context optimizer's doing.

    **Read precision comparatively, never absolutely.** Its ceiling is
    `expectations / packet_size` — an item with one ground-truth span
    evaluated against a ten-item packet cannot exceed 0.1 however perfect
    retrieval was, because the other nine are legitimately unlabelled
    rather than wrong. The number is meaningful when comparing two
    configurations over the same dataset and meaningless as a grade.
    """

    if not packet_items:
        return ContextScores(precision=0.0, recall=0.0)

    useful = sum(
        1
        for result in packet_items
        if any(
            expectation.satisfied_by(result.source_uri, result.content)
            for expectation in item.expectations
        )
    )
    precision = useful / len(packet_items)
    recall = (
        len(satisfied_expectations(item, packet_items, len(packet_items))) / len(item.expectations)
        if item.expectations
        else 0.0
    )
    return ContextScores(precision=precision, recall=recall)


def citation_accuracy(item: DatasetItem, answer: GroundedAnswer) -> float:
    """Fraction of citations pointing at a document that satisfies an
    expectation.

    A citation to the right document but the wrong passage still counts
    here, because at this granularity the claim being checked is "this
    citation is not spurious". Passage-level correctness needs the
    deterministic verifier (Phase 6).
    """

    if not answer.citations:
        return 0.0

    filenames = {expectation.source_filename for expectation in item.expectations}
    correct = sum(
        1
        for citation in answer.citations
        if any(citation.source_uri.endswith(name) for name in filenames)
    )
    return correct / len(answer.citations)


def citation_completeness(item: DatasetItem, answer: GroundedAnswer) -> float:
    """Fraction of expected source documents the answer actually cited.

    The metric that catches an answer which found a conflict and cited only
    one side of it — right, in the sense of not being wrong, and incomplete
    in a way accuracy alone cannot see.
    """

    expected = {expectation.source_filename for expectation in item.expectations}
    if not expected:
        return 0.0

    cited = {
        name
        for name in expected
        if any(citation.source_uri.endswith(name) for citation in answer.citations)
    }
    return len(cited) / len(expected)


def abstention_correct(item: DatasetItem, answer: GroundedAnswer) -> bool:
    """Did the system abstain exactly when it should have?

    Both directions are failures and they are different failures: answering
    an unanswerable query is a hallucination, while abstaining on an
    answerable one is a retrieval or grounding miss. The runner counts them
    separately for that reason.
    """

    return answer.abstained == item.unanswerable
