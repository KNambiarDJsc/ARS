"""Persistence for the canonical data plane.

The only place that translates between `core.schemas` domain objects and
SQLAlchemy rows. Retrieval, ingestion, and generation all speak domain
objects; nothing outside this module builds an ORM instance.

Access scope is applied *in the query*, not after it. Filtering in Python
after fetching means a tenant's `top_k` budget gets spent on rows it may
not see, and it puts the enforcement one forgotten `if` away from failing
open.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from core.schemas.common import AccessScope, Provenance, TemporalValidity
from core.schemas.document import Chunk, Document, DocumentSection
from core.schemas.enums import ChunkingStrategy, ChunkType
from storage.database.models import ChunkORM, DocumentORM, DocumentSectionORM


def save_document(
    session: Session,
    document: Document,
    sections: Sequence[DocumentSection],
    chunks: Sequence[Chunk],
) -> None:
    """Write a document and replace its sections and chunks.

    Replace, not merge. Re-ingesting an edited file leaves the old chunks
    orphaned but still indexed otherwise — and an orphaned chunk is worse
    than a missing one, because it can be retrieved and cited as though the
    text it quotes still existed.
    """

    session.execute(delete(ChunkORM).where(ChunkORM.document_id == document.id))
    session.execute(delete(DocumentSectionORM).where(DocumentSectionORM.document_id == document.id))
    session.flush()

    existing = session.get(DocumentORM, document.id)
    if existing is not None:
        session.delete(existing)
        session.flush()

    session.add(_document_to_orm(document))
    session.flush()
    session.add_all(_section_to_orm(section) for section in sections)
    session.flush()
    session.add_all(_chunk_to_orm(chunk) for chunk in chunks)
    session.flush()


def iter_chunks(session: Session, access: AccessScope) -> list[Chunk]:
    """Every chunk visible to `access`, ordered deterministically.

    Used to build sparse indexes at ingest time. Ordering is fixed so two
    builds over an unchanged corpus produce an identical artifact.
    """

    stmt = (
        select(ChunkORM, DocumentORM)
        .join(DocumentORM, ChunkORM.document_id == DocumentORM.id)
        .where(ChunkORM.tenant_id == access.tenant_id)
        .order_by(ChunkORM.document_id, ChunkORM.id)
    )
    if access.workspace_id is not None:
        stmt = stmt.where(ChunkORM.workspace_id == access.workspace_id)

    return [_chunk_from_orm(chunk, doc) for chunk, doc in session.execute(stmt).all()]


def get_chunks(session: Session, chunk_ids: Iterable[str], access: AccessScope) -> dict[str, Chunk]:
    """Hydrate chunks by ID, scoped to `access`. Missing IDs are absent.

    Returned as a mapping because callers have a ranked ID list and need to
    preserve their own order — the database has no opinion about relevance.
    """

    ids = list(chunk_ids)
    if not ids:
        return {}

    stmt = (
        select(ChunkORM, DocumentORM)
        .join(DocumentORM, ChunkORM.document_id == DocumentORM.id)
        .where(ChunkORM.id.in_(ids))
        .where(ChunkORM.tenant_id == access.tenant_id)
    )
    if access.workspace_id is not None:
        stmt = stmt.where(ChunkORM.workspace_id == access.workspace_id)

    return {chunk.id: _chunk_from_orm(chunk, doc) for chunk, doc in session.execute(stmt).all()}


def count_chunks(session: Session, access: AccessScope) -> int:
    stmt = select(ChunkORM.id).where(ChunkORM.tenant_id == access.tenant_id)
    if access.workspace_id is not None:
        stmt = stmt.where(ChunkORM.workspace_id == access.workspace_id)
    return len(session.execute(stmt).all())


def get_document(session: Session, document_id: str, access: AccessScope) -> Document | None:
    orm = session.get(DocumentORM, document_id)
    if orm is None or orm.tenant_id != access.tenant_id:
        return None
    if access.workspace_id is not None and orm.workspace_id != access.workspace_id:
        return None
    return _document_from_orm(orm)


# --- translation -----------------------------------------------------------


def _document_to_orm(document: Document) -> DocumentORM:
    return DocumentORM(
        id=document.id,
        source_uri=document.source_uri,
        filename=document.filename,
        mime_type=document.mime_type,
        title=document.title,
        created_at=document.created_at,
        updated_at=document.updated_at,
        ingested_at=document.provenance.ingested_at,
        parser_version=document.provenance.parser_version,
        version=document.version,
        content_hash=document.content_hash,
        tenant_id=document.access.tenant_id,
        workspace_id=document.access.workspace_id,
        permissions=list(document.access.permissions),
        metadata_=dict(document.metadata),
        structure=dict(document.structure),
    )


def _document_from_orm(orm: DocumentORM) -> Document:
    return Document(
        id=orm.id,
        source_uri=orm.source_uri,
        filename=orm.filename,
        mime_type=orm.mime_type,
        title=orm.title,
        created_at=orm.created_at,
        updated_at=orm.updated_at,
        version=orm.version,
        content_hash=orm.content_hash,
        access=AccessScope(
            tenant_id=orm.tenant_id,
            workspace_id=orm.workspace_id,
            permissions=tuple(orm.permissions or ()),
        ),
        metadata=dict(orm.metadata_ or {}),
        structure=dict(orm.structure or {}),
        provenance=Provenance(
            document_id=orm.id,
            source_uri=orm.source_uri,
            document_version=orm.version,
            content_hash=orm.content_hash,
            ingested_at=orm.ingested_at,
            parser_version=orm.parser_version,
        ),
    )


def _section_to_orm(section: DocumentSection) -> DocumentSectionORM:
    return DocumentSectionORM(
        id=section.id,
        document_id=section.document_id,
        parent_id=section.parent_id,
        title=section.title,
        path=section.path,
        level=section.level,
        order=section.order,
        page_start=section.page_start,
        page_end=section.page_end,
        char_start=section.char_start,
        char_end=section.char_end,
        content=section.content,
    )


def _chunk_to_orm(chunk: Chunk) -> ChunkORM:
    return ChunkORM(
        id=chunk.id,
        document_id=chunk.document_id,
        section_id=chunk.section_id,
        parent_chunk_id=chunk.parent_chunk_id,
        content=chunk.content,
        section_path=chunk.provenance.section_path,
        chunk_type=chunk.chunk_type.value,
        chunking_strategy=chunk.chunking_strategy.value,
        chunking_version=chunk.chunking_version,
        token_count=chunk.token_count,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        content_hash=chunk.content_hash,
        valid_from=chunk.temporal_validity.valid_from,
        valid_to=chunk.temporal_validity.valid_to,
        source_timestamp=chunk.temporal_validity.source_timestamp,
        tenant_id=chunk.access.tenant_id,
        workspace_id=chunk.access.workspace_id,
        permissions=list(chunk.access.permissions),
        metadata_=dict(chunk.metadata),
        embedding_version=chunk.provenance.embedding_version,
        parser_version=chunk.provenance.parser_version,
    )


def _chunk_from_orm(orm: ChunkORM, document: DocumentORM) -> Chunk:
    return Chunk(
        id=orm.id,
        document_id=orm.document_id,
        section_id=orm.section_id,
        parent_chunk_id=orm.parent_chunk_id,
        content=orm.content,
        chunk_type=ChunkType(orm.chunk_type),
        chunking_strategy=ChunkingStrategy(orm.chunking_strategy),
        chunking_version=orm.chunking_version,
        token_count=orm.token_count,
        page_start=orm.page_start,
        page_end=orm.page_end,
        char_start=orm.char_start,
        char_end=orm.char_end,
        content_hash=orm.content_hash,
        temporal_validity=TemporalValidity(
            valid_from=orm.valid_from,
            valid_to=orm.valid_to,
            source_timestamp=orm.source_timestamp,
        ),
        access=AccessScope(
            tenant_id=orm.tenant_id,
            workspace_id=orm.workspace_id,
            permissions=tuple(orm.permissions or ()),
        ),
        metadata=dict(orm.metadata_ or {}),
        provenance=Provenance(
            document_id=orm.document_id,
            source_uri=document.source_uri,
            document_version=document.version,
            content_hash=orm.content_hash,
            ingested_at=document.ingested_at or datetime.now(UTC),
            section_path=orm.section_path,
            page_start=orm.page_start,
            page_end=orm.page_end,
            char_start=orm.char_start,
            char_end=orm.char_end,
            parser_version=orm.parser_version,
            chunker_version=orm.chunking_version,
            embedding_version=orm.embedding_version,
        ),
    )
