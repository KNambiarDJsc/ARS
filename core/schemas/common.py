"""Shared value objects reused across every domain schema.

`Provenance` and `AccessScope` are embedded (not inherited) by
`Document`, `Chunk`, `EvidenceItem`, etc. so every retrievable unit carries
its own tenant/permission/version/temporal facts, per the evidence contract
in the ARIP skill (source version, content hash, tenant, permissions,
provenance, temporal validity are mandatory on every evidence object).
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ARIPModel(BaseModel):
    """Base class for all ARIP domain schemas: immutable, no extra fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class AccessScope(ARIPModel):
    """Tenant/workspace/permission context a piece of data or a request carries."""

    tenant_id: str
    workspace_id: str | None = None
    permissions: tuple[str, ...] = Field(default_factory=tuple)


class TemporalValidity(ARIPModel):
    """The time window during which a fact is considered valid.

    `valid_to=None` means "still valid / open-ended". This is distinct from
    `source_timestamp`, which is when the source document itself was
    authored or observed.
    """

    valid_from: datetime | None = None
    valid_to: datetime | None = None
    source_timestamp: datetime | None = None

    def is_valid_at(self, at: datetime) -> bool:
        if self.valid_from is not None and at < self.valid_from:
            return False
        return not (self.valid_to is not None and at > self.valid_to)


class Provenance(ARIPModel):
    """Machine-readable lineage for any retrievable/citable unit.

    Every chunk and evidence item must be traceable back to file, document,
    page, section, offsets, content hash, version, source URI, and the
    pipeline versions that produced it.
    """

    document_id: str
    source_uri: str
    document_version: str
    content_hash: str
    ingested_at: datetime

    section_path: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None

    parser_version: str | None = None
    chunker_version: str | None = None
    embedding_version: str | None = None

    def citation_label(self) -> str:
        parts = [self.source_uri]
        if self.page_start is not None:
            page = (
                f"page {self.page_start}"
                if self.page_end in (None, self.page_start)
                else f"pages {self.page_start}-{self.page_end}"
            )
            parts.append(page)
        if self.section_path:
            parts.append(f'section "{self.section_path}"')
        return "Source: " + ", ".join(parts)
