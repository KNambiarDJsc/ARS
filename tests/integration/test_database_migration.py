"""Integration test: SQLAlchemy models round-trip through the actual schema
(created directly from metadata here — the Alembic migration itself is
exercised manually via `make dev` / `alembic upgrade head`, not re-run per
test to keep the suite fast)."""

from __future__ import annotations

from datetime import UTC, datetime

from storage.database.models import DocumentORM


def test_document_orm_roundtrip(db_session):
    doc = DocumentORM(
        id="doc-1",
        source_uri="file:///a.pdf",
        filename="a.pdf",
        mime_type="application/pdf",
        title="Test Doc",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        updated_at=datetime(2026, 1, 1, tzinfo=UTC),
        # Distinct from created_at/updated_at on purpose: those describe
        # the source, this describes when ARIP took its copy.
        ingested_at=datetime(2026, 8, 23, tzinfo=UTC),
        parser_version="markdown/1",
        version="1",
        content_hash="abc123",
        tenant_id="acme",
        permissions=["read_documents"],
    )
    db_session.add(doc)
    db_session.commit()

    fetched = db_session.get(DocumentORM, "doc-1")
    assert fetched is not None
    assert fetched.filename == "a.pdf"
    assert fetched.permissions == ["read_documents"]
    assert fetched.ingested_at.year == 2026
    assert fetched.parser_version == "markdown/1"
