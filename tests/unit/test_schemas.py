from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from core.schemas import (
    AccessScope,
    Chunk,
    ChunkingStrategy,
    ChunkType,
    EvidenceDelta,
    Provenance,
    RetrievalMethod,
)


def _provenance(**overrides) -> Provenance:
    defaults = dict(
        document_id="doc-1",
        source_uri="file:///doc.pdf",
        document_version="1",
        content_hash="abc123",
        ingested_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    defaults.update(overrides)
    return Provenance(**defaults)


def test_provenance_citation_label_includes_page_and_section():
    prov = _provenance(page_start=17, page_end=17, section_path="Results")
    label = prov.citation_label()
    assert "page 17" in label
    assert 'section "Results"' in label
    assert "file:///doc.pdf" in label


def test_chunk_requires_access_scope():
    with pytest.raises(ValidationError):
        Chunk(
            id="c1",
            document_id="doc-1",
            content="hello",
            chunk_type=ChunkType.PASSAGE,
            chunking_strategy=ChunkingStrategy.RECURSIVE,
            chunking_version="v1",
            token_count=1,
            content_hash="x",
            provenance=_provenance(),
        )  # missing `access`


def test_chunk_is_frozen():
    chunk = Chunk(
        id="c1",
        document_id="doc-1",
        content="hello",
        chunk_type=ChunkType.PASSAGE,
        chunking_strategy=ChunkingStrategy.RECURSIVE,
        chunking_version="v1",
        token_count=1,
        content_hash="x",
        access=AccessScope(tenant_id="t1"),
        provenance=_provenance(),
    )
    with pytest.raises(ValidationError):
        chunk.content = "changed"


def test_evidence_delta_total_penalizes_redundancy():
    high_gain = EvidenceDelta(new_claim_coverage=1.0)
    redundant = EvidenceDelta(redundancy=1.0)
    assert high_gain.total > redundant.total


def test_retrieval_method_enum_values_stable():
    assert RetrievalMethod.HYBRID == "hybrid"
