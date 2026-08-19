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
