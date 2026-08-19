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

    @abstractmethod
    def chunk(self, document: Document, sections: list[DocumentSection]) -> list[Chunk]:
        """Split a parsed document into chunks, preserving provenance."""
