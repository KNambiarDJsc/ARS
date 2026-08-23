"""Shared enums used across domain schemas.

Kept in one module so the same vocabulary is used by the DB layer, the
Pydantic schemas, and the trace/evidence system — never redefine these
per-module.
"""

from __future__ import annotations

from enum import StrEnum


class ChunkType(StrEnum):
    ATOMIC_CITATION_SPAN = "atomic_citation_span"
    PASSAGE = "passage"
    PARENT_SECTION = "parent_section"
    DOCUMENT_SUMMARY = "document_summary"
    PROPOSITION = "proposition"
    TABLE_ROW = "table_row"
    CODE_NODE = "code_node"
    SPATIAL_FEATURE = "spatial_feature"
    EVENT_VERSION = "event_version"


class ChunkingStrategy(StrEnum):
    FIXED_TOKEN = "fixed_token"
    RECURSIVE = "recursive"
    SENTENCE = "sentence"
    SEMANTIC = "semantic"
    MARKDOWN_AWARE = "markdown_aware"
    HTML_AWARE = "html_aware"
    PARENT_CHILD = "parent_child"
    HIERARCHICAL = "hierarchical"
    SLIDING_WINDOW = "sliding_window"
    PROPOSITION = "proposition"
    TABLE_AWARE = "table_aware"
    CODE_AWARE = "code_aware"
    CONTEXTUALIZED = "contextualized"


class RetrievalMethod(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"
    METADATA = "metadata"
    TEMPORAL = "temporal"
    SQL = "sql"
    GRAPH = "graph"
    WIKI = "wiki"
    PARENT_EXPANSION = "parent_expansion"


class QueryType(StrEnum):
    FACTUAL = "factual"
    SEMANTIC = "semantic"
    EXACT_MATCH = "exact_match"
    MULTI_HOP = "multi_hop"
    TEMPORAL = "temporal"
    COMPARATIVE = "comparative"
    CAUSE_EFFECT = "cause_effect"
    ENTITY_RELATION = "entity_relation"
    CONFLICT = "conflict"
    UNKNOWN = "unknown"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ControllerType(StrEnum):
    FAST_PATH = "fast_path"
    ADAPTIVE = "adaptive"
    DEEP_REASONING = "deep_reasoning"


class RetrievalActionType(StrEnum):
    SEARCH_BM25 = "search_bm25"
    SEARCH_DENSE = "search_dense"
    SEARCH_HYBRID = "search_hybrid"
    SEARCH_METADATA = "search_metadata"
    SEARCH_TEMPORAL = "search_temporal"
    SEARCH_SQL = "search_sql"
    SEARCH_PARENT = "search_parent"
    SEARCH_ENTITY = "search_entity"
    SEARCH_NEIGHBORS = "search_neighbors"
    SEARCH_WIKI = "search_wiki"
    DECOMPOSE_QUERY = "decompose_query"
    REWRITE_QUERY = "rewrite_query"
    RERANK = "rerank"
    VERIFY = "verify"


class PolicyDecisionType(StrEnum):
    ALLOW = "allow"
    REJECT = "reject"
    STOP = "stop"
    ESCALATE = "escalate"


class ClaimStatus(StrEnum):
    PROPOSED = "proposed"
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNVERIFIED = "unverified"
    RETRACTED = "retracted"


class ConflictType(StrEnum):
    VALUE_MISMATCH = "value_mismatch"
    TEMPORAL_SUPERSESSION = "temporal_supersession"
    SOURCE_AUTHORITY = "source_authority"
    LOGICAL_CONTRADICTION = "logical_contradiction"


class ConflictResolutionStatus(StrEnum):
    UNRESOLVED = "unresolved"
    RESOLVED_BY_VERSION = "resolved_by_version"
    RESOLVED_BY_DATE = "resolved_by_date"
    RESOLVED_BY_AUTHORITY = "resolved_by_authority"
    RESOLVED_BY_EVIDENCE = "resolved_by_evidence"
    UNRESOLVABLE = "unresolvable"


class FailureLabel(StrEnum):
    WRONG_CHUNK = "wrong_chunk"
    MISSING_CHUNK = "missing_chunk"
    WRONG_QUERY = "wrong_query"
    WRONG_RETRIEVER = "wrong_retriever"
    WRONG_RERANKING = "wrong_reranking"
    WRONG_DECOMPOSITION = "wrong_decomposition"
    GRAPH_MISS = "graph_miss"
    TEMPORAL_MISMATCH = "temporal_mismatch"
    SOURCE_CONFLICT = "source_conflict"
    CONTEXT_OVERFLOW = "context_overflow"
    CONTEXT_LOSS = "context_loss"
    HALLUCINATION = "hallucination"
    PREMATURE_TERMINATION = "premature_termination"
    OVER_RETRIEVAL = "over_retrieval"
    WRONG_CONTROLLER = "wrong_controller"
    POLICY_REJECTION = "policy_rejection"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CITATION_ERROR = "citation_error"


# --- Self-learning plane (see docs/self-learning.md) ---


class LearningLayer(StrEnum):
    """The six layers of the ARIP learning stack.

    Layers are cumulative: a higher layer may not be enabled for a
    policy target until the layer below it is producing trustworthy data.
    """

    TELEMETRY = "telemetry"
    DETERMINISTIC_ADAPTATION = "deterministic_adaptation"
    SUPERVISED = "supervised"
    BANDIT_ROUTING = "bandit_routing"
    INDEX_EVOLUTION = "index_evolution"
    OUTCOME_OPTIMIZATION = "outcome_optimization"


class FeedbackSource(StrEnum):
    """Where a learning signal came from.

    Provenance for learning signals, exactly as `Provenance` is for
    evidence: a label is only as trustworthy as the source it came from
    (see `SignalStrength`).
    """

    EXPLICIT_RATING = "explicit_rating"
    CITATION_INTERACTION = "citation_interaction"
    USER_CORRECTION = "user_correction"
    WORKFLOW_OUTCOME = "workflow_outcome"
    RETRIEVAL_TRACE = "retrieval_trace"
    VERIFIER = "verifier"
    LATENCY_BUDGET = "latency_budget"
    COST_BUDGET = "cost_budget"
    HUMAN_REVIEW = "human_review"


class SignalStrength(StrEnum):
    """How much a signal may be trusted as a training label.

    WEAK signals (a click, a short dwell) are never ground truth on their
    own — they may only shade a label that a STRONG source already
    supports. Enforced by `TrainingLabel`, not by convention.
    """

    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"


class LearnedPolicyType(StrEnum):
    """What a learned policy is allowed to decide.

    This enum IS the learnable surface: anything not listed here is a
    human-approved control and can never be changed by the learning loop
    (see `learning.boundary`).
    """

    QUERY_CLASSIFIER = "query_classifier"
    RISK_CLASSIFIER = "risk_classifier"
    RETRIEVAL_ROUTER = "retrieval_router"
    FUSION_WEIGHTS = "fusion_weights"
    CHUNKING_DEFAULT = "chunking_default"
    RERANKER_SELECTION = "reranker_selection"
    CONTEXT_COMPRESSION = "context_compression"
    MODEL_ROUTER = "model_router"
    STOPPING_POLICY = "stopping_policy"
    ABSTENTION_CALIBRATION = "abstention_calibration"
    CACHE_POLICY = "cache_policy"
    LATENCY_PREDICTOR = "latency_predictor"
    COST_PREDICTOR = "cost_predictor"


class LearnedPolicyStatus(StrEnum):
    """Lifecycle of a policy artifact in the registry.

    Only ACTIVE serves production traffic unshadowed. SHADOW runs beside
    the deterministic baseline and its decisions are recorded but never
    executed; CANARY serves a bounded slice.
    """

    DRAFT = "draft"
    SHADOW = "shadow"
    CANARY = "canary"
    ACTIVE = "active"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"
    RETIRED = "retired"


class PromotionGate(StrEnum):
    """The gates a candidate policy must clear before promotion."""

    OFFLINE_QUALITY = "offline_quality"
    SAFETY = "safety"
    RELIABILITY = "reliability"
    LATENCY = "latency"
    COST = "cost"
    ROBUSTNESS = "robustness"
    REPRODUCIBILITY = "reproducibility"
    HUMAN_REVIEW = "human_review"
