"""The final response contract (BOUNDARY 8: Answer + Citations + Confidence
+ Trace).

`GroundedAnswer` is what the Phase 1 vertical slice must produce and what
the CLI and API both render. It exists as a schema rather than as an ad-hoc
dict because the Phase 1 definition of done enumerates exactly what a
caller receives — answer, citations, source spans, retrieval scores,
reranker scores, latency breakdown, trace ID, confidence — and a dict makes
it far too easy to ship an answer that quietly dropped one of them.

The central invariant: a substantive answer carries citations. Abstaining
is always allowed; answering without evidence is not.
"""

from __future__ import annotations

from pydantic import Field, model_validator

from core.schemas.common import ARIPModel
from core.schemas.contract import VerificationResult
from core.schemas.enums import RetrievalMethod


class Citation(ARIPModel):
    """One citation: a claim in the answer tied back to an exact span.

    Everything needed to re-locate the span in the source is carried here,
    not looked up later — a citation that requires a live database to
    interpret is not provenance, it is a foreign key.
    """

    evidence_id: str
    chunk_id: str
    document_id: str
    source_uri: str
    source_span: str
    label: str

    document_version: str
    content_hash: str
    section_path: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None

    retrieval_method: RetrievalMethod
    retrieval_score: float
    reranker_score: float | None = None


class RetrievalBranchSummary(ARIPModel):
    """What one retrieval branch contributed, for the trace and the CLI.

    A branch that failed or timed out stays in this list with
    `succeeded=False`. Dropping it would turn "the dense branch died" into
    the indistinguishable "the dense branch found nothing".
    """

    retrieval_method: RetrievalMethod
    candidate_count: int = Field(ge=0)
    latency_ms: float
    succeeded: bool = True
    timed_out: bool = False
    top_score: float | None = None
    error: str | None = None


class LatencyBreakdown(ARIPModel):
    """Per-component latency, measured independently.

    method.txt requires these tracked separately (parsing, embedding,
    sparse, dense, fusion, reranking, graph, SQL, evidence, generation)
    before anything is optimized. Fields are optional because a given path
    does not run every component — an unset field means "did not run",
    which is different from 0.0 meaning "ran and was instant".
    """

    normalization_ms: float | None = None
    embedding_ms: float | None = None
    sparse_retrieval_ms: float | None = None
    dense_retrieval_ms: float | None = None
    graph_retrieval_ms: float | None = None
    sql_retrieval_ms: float | None = None
    fusion_ms: float | None = None
    reranking_ms: float | None = None
    context_optimization_ms: float | None = None
    evidence_processing_ms: float | None = None
    generation_ms: float | None = None
    total_ms: float

    def as_dict(self) -> dict[str, float]:
        """Only the components that actually ran — suitable for
        `LearningTrajectory.latency_breakdown_ms` and trace payloads."""

        return {
            name: value
            for name, value in self.__dict__.items()
            if name != "total_ms" and value is not None
        }


class GroundedAnswer(ARIPModel):
    """The complete response to one query.

    Produced only from an `EvidencePacket` — the generator never sees the
    corpus (BOUNDARY 7), so every citation here traces to an evidence item
    that was actually retrieved and verified.
    """

    trace_id: str
    query: str
    answer: str
    citations: tuple[Citation, ...] = Field(default_factory=tuple)
    confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool = False
    abstention_reason: str | None = None

    retrieval_summary: tuple[RetrievalBranchSummary, ...] = Field(default_factory=tuple)
    latency: LatencyBreakdown
    verification: VerificationResult | None = None

    model: str | None = None
    index_generation_id: str | None = None
    evidence_item_count: int = Field(default=0, ge=0)
    context_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _substantive_answers_must_be_cited(self) -> GroundedAnswer:
        """No uncited answers.

        Abstaining is always available and always acceptable. What is not
        acceptable is text that reads as an answer with nothing behind it —
        that is the failure mode the entire evidence plane exists to
        prevent.
        """

        if not self.abstained and self.answer.strip() and not self.citations:
            raise ValueError(
                "a non-abstaining answer must carry at least one citation; "
                "abstain instead of answering without evidence"
            )
        return self

    @model_validator(mode="after")
    def _abstention_must_say_why(self) -> GroundedAnswer:
        if self.abstained and not self.abstention_reason:
            raise ValueError("abstained=True requires abstention_reason")
        return self

    @property
    def cited_source_uris(self) -> tuple[str, ...]:
        """Unique source URIs, in first-cited order."""

        seen: dict[str, None] = {}
        for citation in self.citations:
            seen.setdefault(citation.source_uri, None)
        return tuple(seen)
