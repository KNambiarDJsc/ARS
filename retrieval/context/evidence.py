"""Candidate -> EvidenceItem -> EvidencePacket.

BOUNDARY 7: the Grounded Generator sees an `EvidencePacket` and nothing
else. This module is where retrieval output stops being "search results"
and becomes evidence — which means, concretely, that each item acquires the
identity and locator a citation needs, and the bundle acquires a token
budget.

The distinction matters because it is the boundary where quantity stops.
Retrieval is allowed to return a hundred candidates; a packet is bounded by
construction. Handing generation an unbounded retrieval dump is the failure
this type exists to make impossible.
"""

from __future__ import annotations

from collections.abc import Sequence

from core.provenance import evidence_id
from core.schemas.evidence import EvidenceCandidate, EvidenceItem, EvidencePacket
from core.text import estimate_tokens


def source_span(candidate: EvidenceCandidate) -> str:
    """A compact human-readable locator for the cited text.

    Ordered from most to least useful when checking a quote by hand: the
    section you would look under, the page you would turn to, then the
    character range for anything mechanical.
    """

    provenance = candidate.provenance
    parts: list[str] = []

    if provenance.section_path:
        parts.append(provenance.section_path)
    if provenance.page_start is not None:
        if provenance.page_end in (None, provenance.page_start):
            parts.append(f"p. {provenance.page_start}")
        else:
            parts.append(f"pp. {provenance.page_start}-{provenance.page_end}")
    if provenance.char_start is not None and provenance.char_end is not None:
        parts.append(f"chars {provenance.char_start}-{provenance.char_end}")

    return " | ".join(parts) if parts else "whole document"


def to_evidence_items(
    trace_id: str,
    candidates: Sequence[EvidenceCandidate],
    *,
    reranker_scores: dict[str, float] | None = None,
    retrieval_scores: dict[str, float] | None = None,
) -> tuple[EvidenceItem, ...]:
    """Promote ranked candidates into citable evidence.

    `score` keeps the retrieval/fusion score and `reranker_score` keeps the
    reranker's, rather than one overwriting the other. Phase 2 needs both
    to answer "did reranking help?", and a single collapsed number cannot.
    """

    reranker_scores = reranker_scores or {}
    retrieval_scores = retrieval_scores or {}

    return tuple(
        EvidenceItem(
            id=evidence_id(trace_id, candidate.chunk_id),
            chunk_id=candidate.chunk_id,
            document_id=candidate.document_id,
            source_uri=candidate.provenance.source_uri,
            source_span=source_span(candidate),
            content=candidate.content,
            score=retrieval_scores.get(candidate.chunk_id, candidate.score),
            retrieval_method=candidate.retrieval_method,
            reranker_score=reranker_scores.get(candidate.chunk_id),
            temporal_validity=candidate.temporal_validity,
            provenance=candidate.provenance,
        )
        for candidate in candidates
    )


def to_packet(
    trace_id: str,
    query: str,
    items: Sequence[EvidenceItem],
) -> EvidencePacket:
    return EvidencePacket(
        trace_id=trace_id,
        query=query,
        items=tuple(items),
        token_count=sum(estimate_tokens(item.content) for item in items),
    )
