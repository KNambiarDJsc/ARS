"""Turn `[E1]` markers in an answer into provenance-backed `Citation`s.

STEP 19 of `method.txt`: provenance-aware citations. The marker the model
emits is a pointer; this module resolves it against the evidence packet
that produced it, so what reaches the caller carries source URI, document
version, content hash, section, page, and character offsets — everything
needed to check the quote rather than to trust it.

Two failure modes are handled explicitly rather than swallowed:

- **A marker with no matching evidence.** A model can emit `[E9]` when only
  five items were supplied. Those are dropped and reported, never rendered
  as a citation that points nowhere.
- **An answer with no markers at all.** That is not a citation problem, it
  is an ungrounded answer, and `GroundedAnswer` refuses to be constructed
  with a substantive body and no citations. Detecting it here means the
  caller can abstain instead of hitting a validation error.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.schemas.answer import Citation
from core.schemas.evidence import EvidencePacket
from core.text.evidence_format import CITATION_RE, cited_indices


@dataclass(frozen=True)
class CitationResolution:
    citations: tuple[Citation, ...]
    answer: str
    invalid_markers: tuple[int, ...]

    @property
    def has_citations(self) -> bool:
        return bool(self.citations)


def resolve(answer: str, packet: EvidencePacket) -> CitationResolution:
    """Resolve every `[E]` marker in `answer` against `packet`."""

    valid_range = range(1, len(packet.items) + 1)
    used = cited_indices(answer)

    invalid = tuple(index for index in used if index not in valid_range)
    cleaned = answer
    if invalid:
        invalid_set = set(invalid)
        cleaned = CITATION_RE.sub(
            lambda match: "" if int(match.group(1)) in invalid_set else match.group(0),
            answer,
        )
        # Tidy the double spaces left where a marker was removed, without
        # touching the sentence itself.
        cleaned = " ".join(cleaned.split())

    citations = tuple(_citation_for(packet, index) for index in used if index in valid_range)
    return CitationResolution(citations=citations, answer=cleaned, invalid_markers=invalid)


def _citation_for(packet: EvidencePacket, index: int) -> Citation:
    item = packet.items[index - 1]
    provenance = item.provenance
    return Citation(
        evidence_id=item.id,
        chunk_id=item.chunk_id,
        document_id=item.document_id,
        source_uri=item.source_uri,
        source_span=item.source_span,
        label=f"[E{index}]",
        document_version=provenance.document_version,
        content_hash=provenance.content_hash,
        section_path=provenance.section_path,
        page_start=provenance.page_start,
        page_end=provenance.page_end,
        char_start=provenance.char_start,
        char_end=provenance.char_end,
        retrieval_method=item.retrieval_method,
        retrieval_score=item.score,
        reranker_score=item.reranker_score,
    )
