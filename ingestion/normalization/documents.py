"""Parsed structure -> canonical domain objects.

This is the boundary where an ingestion-internal `ParsedDocument` becomes a
`Document` plus `DocumentSection`s — the canonical data plane's source of
truth, from which every index is a rebuildable projection.

It exists as a separate step because parsers must not be able to invent the
facts assigned here. A parser sees a file; it does not know the tenant, the
workspace, the access scope, or when ingestion happened. Handing it those
would make every parser a place where a tenant boundary could be got wrong.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from core.provenance import content_hash_text, document_id, section_id
from core.schemas.common import AccessScope, Provenance
from core.schemas.document import Document, DocumentSection
from ingestion.parsers.base import ParsedDocument


def to_source_uri(path: Path) -> str:
    """Stable, portable identity for a local file.

    A `file://` URI rather than a raw path so that a citation rendered on
    another machine still says what it points at, and so that non-file
    sources (http, s3) can join the same corpus later without a schema
    change.
    """

    return path.resolve().as_uri()


def normalize(
    parsed: ParsedDocument,
    *,
    access: AccessScope,
    ingested_at: datetime | None = None,
) -> tuple[Document, list[DocumentSection]]:
    """Build the canonical `Document` and its sections from a parse."""

    ingested_at = ingested_at or datetime.now(UTC)
    source_uri = to_source_uri(parsed.source_path)
    doc_id = document_id(access.tenant_id, source_uri)

    # The document version is the content hash, not a counter. Re-ingesting
    # an unchanged file therefore produces an identical version, and an
    # edited one produces a visibly different version — without anyone
    # having to remember to bump something.
    content_hash = content_hash_text(parsed.text)

    stat = _stat(parsed.source_path)

    document = Document(
        id=doc_id,
        source_uri=source_uri,
        filename=parsed.source_path.name,
        mime_type=parsed.mime_type,
        title=parsed.title,
        created_at=stat[0],
        updated_at=stat[1],
        version=content_hash[:16],
        content_hash=content_hash,
        access=access,
        metadata={
            **parsed.metadata,
            "page_count": parsed.page_count,
            "section_count": len(parsed.sections),
            "char_count": len(parsed.text),
        },
        structure={
            "sections": [
                {
                    "order": section.order,
                    "level": section.level,
                    "title": section.title,
                    "path": section.section_path,
                }
                for section in parsed.sections
            ]
        },
        provenance=Provenance(
            document_id=doc_id,
            source_uri=source_uri,
            document_version=content_hash[:16],
            content_hash=content_hash,
            ingested_at=ingested_at,
            parser_version=parsed.parser_version,
        ),
    )

    # Two passes: IDs must exist before any child can name its parent.
    ids_by_order = {
        section.order: section_id(doc_id, section.section_path or str(section.order), section.order)
        for section in parsed.sections
    }

    sections = [
        DocumentSection(
            id=ids_by_order[section.order],
            document_id=doc_id,
            parent_id=(
                ids_by_order.get(section.parent_order) if section.parent_order is not None else None
            ),
            title=section.title,
            path=section.section_path,
            level=section.level,
            order=section.order,
            page_start=section.page_start,
            page_end=section.page_end,
            char_start=section.char_start,
            char_end=section.char_end,
            content=section.content,
        )
        for section in parsed.sections
    ]

    return document, sections


def _stat(path: Path) -> tuple[datetime, datetime]:
    """Filesystem timestamps, falling back to now.

    `created_at` is the source's own age, which temporal reasoning in
    Phase 8 will care about. Where the filesystem cannot supply it, now is
    the honest answer — the alternative, a sentinel date, would look like a
    real fact.
    """

    try:
        stat = path.stat()
    except OSError:
        now = datetime.now(UTC)
        return now, now
    return (
        datetime.fromtimestamp(stat.st_ctime, tz=UTC),
        datetime.fromtimestamp(stat.st_mtime, tz=UTC),
    )
