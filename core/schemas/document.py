"""Document, section, and chunk schemas.

Documents/sections/chunks are the canonical local data plane: the source of
truth. BM25/dense/graph/temporal/summary indexes are rebuildable projections
derived from these, never the other way around.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from core.schemas.common import AccessScope, ARIPModel, Provenance, TemporalValidity
from core.schemas.enums import ChunkingStrategy, ChunkType


class Document(ARIPModel):
    id: str
    source_uri: str
    filename: str
    mime_type: str
    title: str | None = None
    created_at: datetime
    updated_at: datetime
    version: str
    content_hash: str
    access: AccessScope
    metadata: dict[str, Any] = Field(default_factory=dict)
    structure: dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance


class DocumentSection(ARIPModel):
    id: str
    document_id: str
    parent_id: str | None = None
    title: str | None = None
    level: int = 0
    order: int = 0
    page_start: int | None = None
    page_end: int | None = None
    content: str


class Chunk(ARIPModel):
    id: str
    document_id: str
    section_id: str | None = None
    parent_chunk_id: str | None = None
    content: str
    chunk_type: ChunkType
    chunking_strategy: ChunkingStrategy
    chunking_version: str
    token_count: int
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    content_hash: str
    temporal_validity: TemporalValidity = Field(default_factory=TemporalValidity)
    access: AccessScope
    metadata: dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance
