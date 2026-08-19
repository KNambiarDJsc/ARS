"""Evidence-plane schemas: EvidenceItem -> EvidencePacket, and the state the
Evidence-Delta Engine reasons over.

`EvidenceCandidate` is the typed normalization boundary every retrieval
result must pass through before fusion (see BOUNDARY 5 in the skill).
`EvidenceItem` is the ledger's persisted, scored, citable unit.
`EvidencePacket` is the only thing the Grounded Generator ever sees
(BOUNDARY 7) — never a raw retrieval dump.
"""

from __future__ import annotations

from pydantic import Field

from core.schemas.common import ARIPModel, Provenance, TemporalValidity
from core.schemas.enums import RetrievalMethod


class EvidenceCandidate(ARIPModel):
    """Normalized output of a single retrieval branch, pre-fusion.

    Every retriever (BM25, dense, graph, temporal, SQL, wiki, ...) must
    return `EvidenceCandidate` objects — never raw driver-specific results —
    so fusion/rerank/evidence code never special-cases a retrieval method.
    """

    chunk_id: str
    document_id: str
    content: str
    score: float
    retrieval_method: RetrievalMethod
    provenance: Provenance
    temporal_validity: TemporalValidity = Field(default_factory=TemporalValidity)


class EvidenceItem(ARIPModel):
    """A candidate promoted into the Evidence Ledger."""

    id: str
    chunk_id: str
    document_id: str
    source_uri: str
    source_span: str
    content: str
    score: float
    retrieval_method: RetrievalMethod
    reranker_score: float | None = None
    temporal_validity: TemporalValidity = Field(default_factory=TemporalValidity)
    provenance: Provenance
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class EvidencePacket(ARIPModel):
    """The compact, verified bundle handed to the Grounded Generator.

    This is the ONLY thing generation code may read. It must never contain
    more than the reranked/deduplicated/token-budgeted evidence — an
    unbounded retrieval dump is a boundary violation.
    """

    trace_id: str
    query: str
    items: tuple[EvidenceItem, ...]
    claim_ids: tuple[str, ...] = Field(default_factory=tuple)
    token_count: int = 0


class EvidenceDelta(ARIPModel):
    """Marginal information gain from a single retrieval action.

    Computed by the Evidence-Delta Engine after every action; drives the
    deterministic stopping policy (never "does the LLM think it's enough").
    """

    new_claim_coverage: float = 0.0
    new_entity_coverage: float = 0.0
    new_relationship_coverage: float = 0.0
    new_source_coverage: float = 0.0
    contradiction_resolution: float = 0.0
    uncertainty_reduction: float = 0.0
    redundancy: float = 0.0

    weighted_new_claim_coverage: float = 0.2
    weighted_new_entity_coverage: float = 0.15
    weighted_new_relationship_coverage: float = 0.15
    weighted_new_source_coverage: float = 0.15
    weighted_contradiction_resolution: float = 0.15
    weighted_uncertainty_reduction: float = 0.15
    weighted_redundancy: float = 0.15

    @property
    def total(self) -> float:
        return (
            self.weighted_new_claim_coverage * self.new_claim_coverage
            + self.weighted_new_entity_coverage * self.new_entity_coverage
            + self.weighted_new_relationship_coverage * self.new_relationship_coverage
            + self.weighted_new_source_coverage * self.new_source_coverage
            + self.weighted_contradiction_resolution * self.contradiction_resolution
            + self.weighted_uncertainty_reduction * self.uncertainty_reduction
            - self.weighted_redundancy * self.redundancy
        )


class EvidenceState(ARIPModel):
    """Cumulative retrieval state the stopping policy evaluates.

    This is the ledger's summary view — persisted and queryable, never
    hidden inside a controller or a LangGraph checkpoint alone (see
    EVIDENCE-PLANE BOUNDARY in the skill).
    """

    required_claims: tuple[str, ...] = Field(default_factory=tuple)
    covered_claims: tuple[str, ...] = Field(default_factory=tuple)
    covered_entities: tuple[str, ...] = Field(default_factory=tuple)
    covered_relationships: tuple[str, ...] = Field(default_factory=tuple)
    sources_seen: tuple[str, ...] = Field(default_factory=tuple)
    open_contradictions: tuple[str, ...] = Field(default_factory=tuple)
    uncertainty: float = 1.0
    previous_delta: float | None = None
    delta_history: tuple[float, ...] = Field(default_factory=tuple)
    consecutive_low_delta_actions: int = 0
