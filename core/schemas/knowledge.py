"""Extracted knowledge: claims, entities, relationships, conflicts.

Populated by ingestion/entities and ingestion/claims (Phase 3+) and consumed
by the Evidence Ledger and graph/temporal retrievers.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from core.schemas.common import ARIPModel, TemporalValidity
from core.schemas.enums import ClaimStatus, ConflictResolutionStatus, ConflictType


class Claim(ARIPModel):
    id: str
    text: str
    subject: str
    predicate: str
    object: str
    source_evidence_ids: tuple[str, ...] = Field(default_factory=tuple)
    confidence: float = Field(ge=0.0, le=1.0)
    temporal_validity: TemporalValidity = Field(default_factory=TemporalValidity)
    status: ClaimStatus = ClaimStatus.PROPOSED


class Entity(ARIPModel):
    id: str
    canonical_name: str
    entity_type: str
    aliases: tuple[str, ...] = Field(default_factory=tuple)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Relationship(ARIPModel):
    id: str
    source_entity_id: str
    relation: str
    target_entity_id: str
    evidence_ids: tuple[str, ...] = Field(default_factory=tuple)
    confidence: float = Field(ge=0.0, le=1.0)
    temporal_validity: TemporalValidity = Field(default_factory=TemporalValidity)


class Conflict(ARIPModel):
    id: str
    claim_ids: tuple[str, ...]
    description: str
    conflict_type: ConflictType
    resolution_status: ConflictResolutionStatus = ConflictResolutionStatus.UNRESOLVED
    resolution_evidence_ids: tuple[str, ...] = Field(default_factory=tuple)
