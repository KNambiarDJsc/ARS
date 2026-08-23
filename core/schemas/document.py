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
    """A structural unit of a parsed document.

    `char_start`/`char_end` index into the document text the parser
    produced, and `content` is the exact substring they delimit. Chunks
    derive their own offsets by adding to `char_start`, so a citation can
    be checked against the source rather than trusted. A section without
    offsets can still be retrieved, but it cannot be cited precisely.

    `path` is the denormalized breadcrumb (`Results > Latency`). It is
    reconstructable by walking `parent_id`, and stored anyway because every
    citation needs it and no query should have to recurse to render one.
    """

    id: str
    document_id: str
    parent_id: str | None = None
    title: str | None = None
    path: str | None = None
    level: int = 0
    order: int = 0
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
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
