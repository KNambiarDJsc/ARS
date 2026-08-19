"""ARIP domain schemas — Pydantic models only, no business logic.

Import from here (`core.schemas`) rather than the individual submodules
where practical, so callers don't need to know the internal file layout.
"""

from core.schemas.common import AccessScope, ARIPModel, Provenance, TemporalValidity
from core.schemas.contract import AnswerContract, QueryAnalysis, VerificationResult
from core.schemas.document import Chunk, Document, DocumentSection
from core.schemas.enums import (
    ChunkingStrategy,
    ChunkType,
    ClaimStatus,
    ConflictResolutionStatus,
    ConflictType,
    ControllerType,
    FailureLabel,
    PolicyDecisionType,
    QueryType,
    RetrievalActionType,
    RetrievalMethod,
    RiskLevel,
)
from core.schemas.evidence import (
    EvidenceCandidate,
    EvidenceDelta,
    EvidenceItem,
    EvidencePacket,
    EvidenceState,
)
from core.schemas.experiment import (
    EvaluationResult,
    Experiment,
    IndexGeneration,
    IndexGenerationStatus,
)
from core.schemas.knowledge import Claim, Conflict, Entity, Relationship
from core.schemas.policy import ControllerDecision, PolicyDecision
from core.schemas.retrieval import (
    RetrievalAction,
    RetrievalFilters,
    RetrievalQuery,
    RetrievalResult,
)
from core.schemas.trace import RetrievalTrace, TraceEvent

__all__ = [
    "ARIPModel",
    "AccessScope",
    "Provenance",
    "TemporalValidity",
    "AnswerContract",
    "QueryAnalysis",
    "VerificationResult",
    "Document",
    "DocumentSection",
    "Chunk",
    "ChunkType",
    "ChunkingStrategy",
    "ClaimStatus",
    "ConflictType",
    "ConflictResolutionStatus",
    "ControllerType",
    "FailureLabel",
    "PolicyDecisionType",
    "QueryType",
    "RetrievalActionType",
    "RetrievalMethod",
    "RiskLevel",
    "EvidenceCandidate",
    "EvidenceItem",
    "EvidencePacket",
    "EvidenceDelta",
    "EvidenceState",
    "Experiment",
    "EvaluationResult",
    "IndexGeneration",
    "IndexGenerationStatus",
    "Claim",
    "Entity",
    "Relationship",
    "Conflict",
    "PolicyDecision",
    "ControllerDecision",
    "RetrievalQuery",
    "RetrievalFilters",
    "RetrievalResult",
    "RetrievalAction",
    "TraceEvent",
    "RetrievalTrace",
]
