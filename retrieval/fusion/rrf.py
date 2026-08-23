"""Reciprocal Rank Fusion.

The default fusion strategy (`docs/retrieval-engineering.md`: "RRF is the
default; weighted score fusion requires calibration evidence").

RRF combines rankings, not scores, and that is the whole point. A BM25
score of 14.2 and a cosine similarity of 0.83 are not comparable — they
have different scales, different distributions, and different sensitivity
to document length. Normalizing them into a shared scale requires
calibration data that Phase 1 does not have and Phase 2 is built to
collect. Until then, rank is the only signal both branches agree on.

    score(d) = sum over branches of 1 / (k + rank(d))

`k` (default 60) damps the influence of top ranks: without it, appearing
first in one branch would outweigh appearing second in every branch.

A document found by two branches beats one found by either alone — that
agreement is the actual value of running branches concurrently, and it is
why fusion happens after normalization to `EvidenceCandidate` rather than
inside any single retriever.
"""

from __future__ import annotations

from collections.abc import Sequence

from core.schemas.enums import RetrievalMethod
from core.schemas.evidence import EvidenceCandidate
from core.schemas.retrieval import RetrievalResult

DEFAULT_K = 60


def reciprocal_rank_fusion(
    results: Sequence[RetrievalResult],
    *,
    top_k: int,
    k: int = DEFAULT_K,
) -> tuple[EvidenceCandidate, ...]:
    """Fuse per-branch rankings into one ordered candidate list.

    Failed branches contribute nothing but are not an error here — the
    trace records why they failed, and fusion over the branches that did
    return is better than failing the whole query because one timed out.
    """

    fused_scores: dict[str, float] = {}
    best_by_chunk: dict[str, EvidenceCandidate] = {}
    found_in: dict[str, set[RetrievalMethod]] = {}

    for result in results:
        if not result.succeeded:
            continue
        for rank, candidate in enumerate(result.candidates, start=1):
            chunk_id = candidate.chunk_id
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            found_in.setdefault(chunk_id, set()).add(candidate.retrieval_method)
            # Keep the first candidate seen for each chunk. Branches return
            # identical content for the same chunk_id — they differ only in
            # score, and the pre-fusion score is preserved in the trace,
            # not here, where it would be misread as comparable.
            best_by_chunk.setdefault(chunk_id, candidate)

    ordered = sorted(fused_scores.items(), key=lambda row: (-row[1], row[0]))

    fused: list[EvidenceCandidate] = []
    for chunk_id, score in ordered[:top_k]:
        candidate = best_by_chunk[chunk_id]
        fused.append(
            candidate.model_copy(
                update={
                    "score": score,
                    "retrieval_method": RetrievalMethod.HYBRID,
                }
            )
        )
    return tuple(fused)


def branch_contributions(
    results: Sequence[RetrievalResult],
) -> dict[str, list[tuple[str, int, float]]]:
    """Per-branch (chunk_id, rank, original score), for the trace.

    Fusion collapses branch scores into one number; a trace that only shows
    the fused score cannot answer "which branch found this, and where did
    it rank?" — which is the first question asked when a fusion change
    regresses.
    """

    return {
        result.retrieval_method.value: [
            (candidate.chunk_id, rank, candidate.score)
            for rank, candidate in enumerate(result.candidates, start=1)
        ]
        for result in results
        if result.succeeded
    }
