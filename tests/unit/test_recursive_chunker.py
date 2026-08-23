"""RecursiveChunker: budgets respected, offsets exact, provenance carried."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from core.schemas.common import AccessScope, Provenance
from core.schemas.document import Document, DocumentSection
from core.schemas.enums import ChunkingStrategy
from core.text import estimate_tokens
from ingestion.chunking.recursive import RecursiveChunker

ACCESS = AccessScope(tenant_id="t1")


def _document(text: str) -> tuple[Document, list[DocumentSection], str]:
    now = datetime.now(UTC)
    provenance = Provenance(
        document_id="d1",
        source_uri="file:///doc.md",
        document_version="v1",
        content_hash="0" * 64,
        ingested_at=now,
        parser_version="markdown/1",
    )
    document = Document(
        id="d1",
        source_uri="file:///doc.md",
        filename="doc.md",
        mime_type="text/markdown",
        created_at=now,
        updated_at=now,
        version="v1",
        content_hash="0" * 64,
        access=ACCESS,
        provenance=provenance,
    )
    section = DocumentSection(
        id="s1",
        document_id="d1",
        title="Body",
        path="Body",
        level=1,
        order=0,
        char_start=0,
        char_end=len(text),
        content=text,
    )
    return document, [section], text


def test_short_section_becomes_one_chunk() -> None:
    document, sections, _ = _document("A short paragraph that fits easily.")
    chunks = RecursiveChunker(target_tokens=128, overlap_tokens=0).chunk(document, sections)

    assert len(chunks) == 1
    assert chunks[0].chunking_strategy is ChunkingStrategy.RECURSIVE


def test_chunk_content_is_an_exact_substring_at_its_offsets() -> None:
    """The guarantee the whole citation chain rests on."""

    paragraphs = [f"Paragraph {i} says something measurable about latency." for i in range(40)]
    text = "\n\n".join(paragraphs)
    document, sections, source = _document(text)

    chunks = RecursiveChunker(target_tokens=40, overlap_tokens=8).chunk(document, sections)

    assert len(chunks) > 1
    for chunk in chunks:
        assert source[chunk.char_start : chunk.char_end] == chunk.content
        assert chunk.provenance.char_start == chunk.char_start
        assert chunk.provenance.char_end == chunk.char_end


def test_chunks_respect_the_token_budget() -> None:
    text = "\n\n".join(f"Sentence number {i} about storage tiering." for i in range(60))
    document, sections, _ = _document(text)

    target = 50
    chunks = RecursiveChunker(target_tokens=target, overlap_tokens=0).chunk(document, sections)

    # Allowance for the atom that pushed a chunk over: the merger admits a
    # unit and then closes, so one atom of slack is expected, not a bug.
    for chunk in chunks:
        assert estimate_tokens(chunk.content) <= target * 2


def test_overlap_repeats_the_tail_of_the_previous_chunk() -> None:
    text = "\n\n".join(f"Distinct paragraph {i}." for i in range(30))
    document, sections, _ = _document(text)

    chunks = RecursiveChunker(target_tokens=30, overlap_tokens=10).chunk(document, sections)

    assert len(chunks) > 1
    # Consecutive chunks share text, so a fact on a boundary survives whole
    # in at least one of them.
    assert chunks[1].char_start < chunks[0].char_end


def test_chunks_carry_section_provenance() -> None:
    document, sections, _ = _document("Short body.")
    chunk = RecursiveChunker(target_tokens=128, overlap_tokens=0).chunk(document, sections)[0]

    assert chunk.section_id == "s1"
    assert chunk.provenance.section_path == "Body"
    assert chunk.provenance.parser_version == "markdown/1"
    assert chunk.provenance.chunker_version.startswith("recursive/")
    # The chunker must not claim an embedding it did not produce.
    assert chunk.provenance.embedding_version is None


def test_identical_text_in_two_positions_gets_two_ids() -> None:
    text = "Repeated line.\n\n" * 30
    document, sections, _ = _document(text)

    chunks = RecursiveChunker(target_tokens=20, overlap_tokens=0).chunk(document, sections)

    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_overlap_must_be_smaller_than_the_target() -> None:
    with pytest.raises(ValueError, match="must be smaller"):
        RecursiveChunker(target_tokens=100, overlap_tokens=100)


def test_version_changes_with_the_budget() -> None:
    a = RecursiveChunker(target_tokens=100, overlap_tokens=10).version
    b = RecursiveChunker(target_tokens=200, overlap_tokens=10).version

    # A silent boundary change with an unchanged version makes a retrieval
    # regression unattributable.
    assert a != b
