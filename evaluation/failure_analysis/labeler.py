"""Deterministic failure labelling.

`method.txt` requires every failed evaluation to carry one or more labels
from the failure taxonomy (`core.schemas.enums.FailureLabel`). The point of
the taxonomy is that "retrieval got worse" is not actionable, whereas
"eleven MISSING_CHUNK and one CONTEXT_LOSS" says exactly which stage to go
and look at.

Every label assigned here is derived from evidence the run already
produced — what retrieval returned, what survived the context budget, what
the answer cited. Nothing is inferred by a model. A label that depends on a
judge would make the failure taxonomy as unreproducible as the judge, and
this taxonomy is meant to be the stable thing you compare across runs.

Labels the taxonomy defines but this cannot yet assign, and why:

- `WRONG_QUERY`, `WRONG_DECOMPOSITION` — need a QueryNormalizer that
  rewrites or decomposes (Phase 4). Phase 1 normalization is whitespace.
- `GRAPH_MISS` — needs a graph retriever (Phase 8).
- `TEMPORAL_MISMATCH`, `SOURCE_CONFLICT` — need temporal reasoning and
  conflict detection (Phase 8). The dataset already contains a
  supersession waiting for them.
- `PREMATURE_TERMINATION` — needs a stopping policy that could have
  continued (Phase 7). One retrieval round cannot stop early.

Assigning those from guesswork would fill the taxonomy with noise, and a
noisy taxonomy is worse than a sparse one: it looks like data.
"""

from __future__ import annotations

from collections.abc import Sequence

from core.schemas.answer import GroundedAnswer
from core.schemas.enums import FailureLabel
from evaluation.datasets.schema import DatasetItem
from evaluation.metrics.retrieval import RetrievedItem, satisfied_expectations


def label_failures(
    item: DatasetItem,
    *,
    retrieved: Sequence[RetrievedItem],
    packet: Sequence[RetrievedItem],
    answer: GroundedAnswer,
    unsatisfiable_count: int = 0,
) -> tuple[FailureLabel, ...]:
    """Label what went wrong, in the order the pipeline could have gone wrong.

    Returns empty for a run that did what it should — including a correct
    abstention on an unanswerable item, which is a success and must not be
    labelled as a failure.
    """

    labels: list[FailureLabel] = []

    if item.unanswerable:
        # The only failure available: it answered anyway.
        if not answer.abstained:
            labels.append(FailureLabel.HALLUCINATION)
        return tuple(labels)

    retrieved_hits = satisfied_expectations(item, retrieved, len(retrieved))
    packet_hits = satisfied_expectations(item, packet, len(packet))
    expected = set(range(len(item.expectations)))

    if not retrieved_hits:
        # Nothing relevant was retrieved at all. If the corpus does contain
        # the span, retrieval missed it; if it does not, the chunker
        # destroyed it and no retriever could have won.
        labels.append(
            FailureLabel.MISSING_CHUNK if unsatisfiable_count == 0 else FailureLabel.WRONG_CHUNK
        )
    elif retrieved_hits != expected:
        # Some evidence found, some not: the ranking put the rest out of
        # reach rather than the index lacking it.
        labels.append(FailureLabel.WRONG_RERANKING)

    if retrieved_hits and not packet_hits:
        # Retrieval found it and the packet does not have it: the context
        # optimizer dropped the only useful evidence.
        labels.append(FailureLabel.CONTEXT_LOSS)
    elif retrieved_hits - packet_hits:
        labels.append(FailureLabel.CONTEXT_OVERFLOW)

    if packet_hits and answer.abstained:
        # The evidence was in front of the model and it declined anyway.
        # Not a retrieval failure — a grounding one.
        labels.append(FailureLabel.PREMATURE_TERMINATION)

    if not answer.abstained and answer.citations:
        filenames = {expectation.source_filename for expectation in item.expectations}
        if not any(
            citation.source_uri.endswith(name)
            for citation in answer.citations
            for name in filenames
        ):
            labels.append(FailureLabel.HALLUCINATION)

    return tuple(labels)


def summarize_labels(
    per_item: Sequence[tuple[FailureLabel, ...]],
) -> dict[str, int]:
    """Counts per label across a run, most frequent first.

    This is the table worth reading after an experiment: it says which
    stage to work on next, which a single quality number never does.
    """

    counts: dict[str, int] = {}
    for labels in per_item:
        for label in labels:
            counts[label.value] = counts.get(label.value, 0) + 1
    return dict(sorted(counts.items(), key=lambda row: (-row[1], row[0])))
