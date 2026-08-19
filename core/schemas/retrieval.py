"""Retrieval fabric schemas: the input/output contract every Retriever
implementation (BM25, dense, hybrid, graph, temporal, SQL, wiki, ...) must
honor, plus the RetrievalAction a controller proposes to the policy layer.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from core.schemas.common import AccessScope, ARIPModel
from core.schemas.enums import RetrievalActionType, RetrievalMethod
from core.schemas.evidence import EvidenceCandidate


class RetrievalFilters(ARIPModel):
    document_ids: tuple[str, ...] = Field(default_factory=tuple)
    valid_at: datetime | None = None
    metadata_filters: dict[str, Any] = Field(default_factory=dict)


class RetrievalQuery(ARIPModel):
    text: str
    access: AccessScope
    top_k: int = 20
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    index_generation_id: str | None = None


class RetrievalResult(ARIPModel):
    """Output of a single retrieval branch — already normalized to
    `EvidenceCandidate`. `succeeded=False` means the branch failed or timed
    out; it must stay visible in the trace, never be silently treated as an
    empty-but-successful result.
    """

    retrieval_method: RetrievalMethod
    candidates: tuple[EvidenceCandidate, ...]
    latency_ms: float
    succeeded: bool = True
    error: str | None = None
    timed_out: bool = False


class RetrievalAction(ARIPModel):
    """A controller's proposal — not yet authorized. Must pass through the
    Policy/Permission Engine and Action Gate before any tool executes.
    """

    action_type: RetrievalActionType
    query: str
    top_k: int = 20
    reason: str
    expected_information_gain: float = Field(ge=0.0, le=1.0, default=0.5)
