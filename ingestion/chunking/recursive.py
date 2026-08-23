"""RecursiveChunker — the Phase 1 default.

Splits each section on progressively finer separators until the pieces fit
the token budget: paragraph, then line, then sentence, then word, then a
hard character cut. The point of the ladder is that a chunk boundary lands
on the most semantically meaningful break available, and only falls back to
a mid-sentence cut for text that offers nothing better (a 4,000-character
unbroken table row, say).

Two properties this guarantees, both of which later phases depend on:

1. **Every chunk's `content` is an exact substring of the document text**,
   located by `char_start`/`char_end`. That is what makes a citation
   verifiable rather than merely plausible, and it is why separators are
   split *around* rather than joined back with a canonical separator.
2. **Chunks carry their section's identity** — `section_id`, `section_path`,
   pages. A retrieved chunk knows where in the document it came from
   without a join.

Overlap is measured in tokens and applied backwards from a chunk's start,
so a fact straddling a boundary appears whole in at least one chunk.
"""

from __future__ import annotations

from datetime import UTC, datetime

from core.config import Settings, get_settings
from core.provenance import chunk_id, content_hash_text
from core.schemas.common import Provenance, TemporalValidity
from core.schemas.document import Chunk, Document, DocumentSection
from core.schemas.enums import ChunkingStrategy, ChunkType
from core.text import estimate_tokens
from ingestion.chunking.base import Chunker

# Bump when a change here would alter chunk boundaries for unchanged input.
# Recorded on every chunk so a retrieval regression can be attributed to a
# chunker change rather than guessed at.
CHUNKER_VERSION = "1"

# Coarse to fine. The empty string is the terminal case: split anywhere.
_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", "; ", " ", "")


class RecursiveChunker(Chunker):
    strategy = ChunkingStrategy.RECURSIVE

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        target_tokens: int | None = None,
        overlap_tokens: int | None = None,
    ) -> None:
        settings = settings or get_settings()
        self.target_tokens = target_tokens or settings.chunk_target_tokens
        self.overlap_tokens = (
            overlap_tokens if overlap_tokens is not None else settings.chunk_overlap_tokens
        )
        if self.overlap_tokens >= self.target_tokens:
            raise ValueError(
                f"chunk_overlap_tokens ({self.overlap_tokens}) must be smaller than "
                f"chunk_target_tokens ({self.target_tokens}); equal or larger means "
                f"every chunk re-emits its predecessor and the index never advances"
            )

    @property
    def version(self) -> str:
        return f"recursive/{CHUNKER_VERSION}/{self.target_tokens}/{self.overlap_tokens}"

    def chunk(self, document: Document, sections: list[DocumentSection]) -> list[Chunk]:
        chunks: list[Chunk] = []
        order = 0

        for section in sections:
            base_offset = section.char_start or 0
            for piece_text, piece_start in self._split(section.content):
                if not piece_text.strip():
                    continue
                chunks.append(
                    self._build_chunk(
                        document=document,
                        section=section,
                        content=piece_text,
                        char_start=base_offset + piece_start,
                        order=order,
                    )
                )
                order += 1

        return chunks

    def _build_chunk(
        self,
        *,
        document: Document,
        section: DocumentSection,
        content: str,
        char_start: int,
        order: int,
    ) -> Chunk:
        content_hash = content_hash_text(content)
        char_end = char_start + len(content)

        provenance = Provenance(
            document_id=document.id,
            source_uri=document.source_uri,
            document_version=document.version,
            content_hash=content_hash,
            ingested_at=document.provenance.ingested_at,
            section_path=section.path,
            page_start=section.page_start,
            page_end=section.page_end,
            char_start=char_start,
            char_end=char_end,
            parser_version=document.provenance.parser_version,
            chunker_version=self.version,
            # Set by the ingest pipeline once the embedder has run; a
            # chunker has no business claiming which model embedded it.
            embedding_version=None,
        )

        return Chunk(
            id=chunk_id(document.id, content_hash, order),
            document_id=document.id,
            section_id=section.id,
            parent_chunk_id=None,
            content=content,
            chunk_type=ChunkType.PASSAGE,
            chunking_strategy=self.strategy,
            chunking_version=self.version,
            token_count=estimate_tokens(content),
            page_start=section.page_start,
            page_end=section.page_end,
            char_start=char_start,
            char_end=char_end,
            content_hash=content_hash,
            temporal_validity=TemporalValidity(
                source_timestamp=document.updated_at or datetime.now(UTC)
            ),
            access=document.access,
            metadata={"section_path": section.path, "order": order},
            provenance=provenance,
        )

    def _split(self, text: str) -> list[tuple[str, int]]:
        """Split `text` into (piece, offset_into_text) pairs.

        Offsets are relative to `text`; the caller adds the section's own
        start. Returning offsets rather than just strings is what keeps the
        exact-substring guarantee — a chunker that returns strings forces
        the caller to `str.find` them back, which silently picks the wrong
        occurrence for any repeated line.
        """

        if estimate_tokens(text) <= self.target_tokens:
            return [(text, 0)]

        units = self._atomize(text, 0, _SEPARATORS)
        return self._merge(units)

    def _atomize(
        self, text: str, offset: int, separators: tuple[str, ...]
    ) -> list[tuple[str, int]]:
        """Break `text` into the largest pieces that fit the budget."""

        if estimate_tokens(text) <= self.target_tokens or not text:
            return [(text, offset)] if text else []

        if not separators:
            return self._hard_split(text, offset)

        separator, rest = separators[0], separators[1:]
        if separator == "":
            return self._hard_split(text, offset)
        if separator not in text:
            return self._atomize(text, offset, rest)

        pieces: list[tuple[str, int]] = []
        cursor = 0
        # Keep the separator attached to the piece that precedes it, so
        # concatenating every piece reproduces `text` byte for byte.
        for part in text.split(separator):
            piece = part + separator
            pieces.append((piece, offset + cursor))
            cursor += len(piece)
        if pieces:
            last_text, last_offset = pieces[-1]
            pieces[-1] = (last_text[: -len(separator)], last_offset)
            if not pieces[-1][0]:
                pieces.pop()

        atoms: list[tuple[str, int]] = []
        for piece, piece_offset in pieces:
            if estimate_tokens(piece) > self.target_tokens:
                atoms.extend(self._atomize(piece, piece_offset, rest))
            elif piece:
                atoms.append((piece, piece_offset))
        return atoms

    def _hard_split(self, text: str, offset: int) -> list[tuple[str, int]]:
        """Last resort: cut on characters.

        Reached only by text with no whitespace at all inside a whole
        budget — a base64 blob, a minified line, a very long URL. The
        character estimate is deliberate: there is no separator left to be
        clever about.
        """

        approx_chars = max(1, self.target_tokens * 4)
        return [
            (text[start : start + approx_chars], offset + start)
            for start in range(0, len(text), approx_chars)
        ]

    def _merge(self, units: list[tuple[str, int]]) -> list[tuple[str, int]]:
        """Greedily pack atoms up to the budget, then step back for overlap."""

        if not units:
            return []

        chunks: list[tuple[str, int]] = []
        current: list[tuple[str, int]] = []
        current_tokens = 0

        for unit_text, unit_offset in units:
            unit_tokens = estimate_tokens(unit_text)
            if current and current_tokens + unit_tokens > self.target_tokens:
                chunks.append(self._join(current))
                current = self._overlap_tail(current)
                current_tokens = sum(estimate_tokens(text) for text, _ in current)
            current.append((unit_text, unit_offset))
            current_tokens += unit_tokens

        if current:
            chunks.append(self._join(current))

        return chunks

    @staticmethod
    def _join(units: list[tuple[str, int]]) -> tuple[str, int]:
        # Atoms keep their separators, so they are contiguous and
        # concatenating them reproduces text[start:end] exactly. That
        # equality is the exact-substring guarantee, and
        # `test_chunk_content_is_an_exact_substring` asserts it directly
        # rather than leaving it as a claim in a comment.
        return "".join(text for text, _ in units), units[0][1]

    def _overlap_tail(self, units: list[tuple[str, int]]) -> list[tuple[str, int]]:
        """The trailing atoms of a finished chunk, to prefix the next one."""

        if self.overlap_tokens <= 0:
            return []
        tail: list[tuple[str, int]] = []
        budget = self.overlap_tokens
        for unit_text, unit_offset in reversed(units):
            unit_tokens = estimate_tokens(unit_text)
            if unit_tokens > budget:
                break
            tail.insert(0, (unit_text, unit_offset))
            budget -= unit_tokens
        return tail
