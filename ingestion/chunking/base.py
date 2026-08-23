"""Chunker interface.

Concrete implementations (RecursiveChunker, SentenceChunker,
MarkdownStructureChunker, ...) land in Phase 1+. Every implementation must
preserve document/section/page/offset provenance and parent/child links —
see core.schemas.document.Chunk.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.schemas.document import Chunk, Document, DocumentSection
from core.schemas.enums import ChunkingStrategy


class Chunker(ABC):
    strategy: ChunkingStrategy

    @property
    @abstractmethod
    def version(self) -> str:
        """Identifier recorded on every chunk this chunker produces.

        Must change whenever the same input would now produce different
        boundaries — including a change to the token budget or the overlap.
        Without it, a retrieval regression after a chunking change is
        indistinguishable from one caused by anything else.
        """

    @abstractmethod
    def chunk(self, document: Document, sections: list[DocumentSection]) -> list[Chunk]:
        """Split a parsed document into chunks, preserving provenance.

        Every returned chunk's `content` must be the exact substring of the
        document text delimited by its `char_start`/`char_end`. Citations
        are checked against that equality."""
