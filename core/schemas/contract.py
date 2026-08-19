"""Query analysis, answer contracts, and verification results.

The Answer Contract is the thing every downstream component (controllers,
evidence-delta stopping policy, verifier) evaluates against — it is decided
once, right after risk classification, and never mutated silently.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import Field

from core.schemas.common import ARIPModel
from core.schemas.enums import QueryType, RiskLevel


class QueryAnalysis(ARIPModel):
    intent: str
    query_type: QueryType
    entities: tuple[str, ...] = Field(default_factory=tuple)
    keywords: tuple[str, ...] = Field(default_factory=tuple)
    time_constraints: tuple[str, ...] = Field(default_factory=tuple)
    requires_exact_match: bool = False
    requires_semantic_search: bool = True
    requires_graph: bool = False
    requires_temporal_search: bool = False
    requires_sql: bool = False
    requires_decomposition: bool = False
    difficulty: float = Field(ge=0.0, le=1.0, default=0.3)
    risk_level: RiskLevel = RiskLevel.LOW
    answer_type: str = "text"
    required_evidence: int = 1
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)


class AnswerContract(ARIPModel):
    citations_required: bool = True
    minimum_evidence_items: int = 1
    required_claim_coverage: float = Field(ge=0.0, le=1.0, default=0.85)
    allow_uncertainty: bool = True
    temporal_constraint: datetime | None = None
    max_hops: int = 5
    max_latency_ms: int = 10_000
    max_retrieval_actions: int = 6


class VerificationResult(ARIPModel):
    supported_claims: tuple[str, ...] = Field(default_factory=tuple)
    unsupported_claims: tuple[str, ...] = Field(default_factory=tuple)
    citation_errors: tuple[str, ...] = Field(default_factory=tuple)
    temporal_errors: tuple[str, ...] = Field(default_factory=tuple)
    conflicts: tuple[str, ...] = Field(default_factory=tuple)
    faithfulness_score: float = Field(ge=0.0, le=1.0, default=0.0)
    coverage_score: float = Field(ge=0.0, le=1.0, default=0.0)
    passed: bool = False
