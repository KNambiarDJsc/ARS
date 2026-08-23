"""Chunking strategies.

`RecursiveChunker` is the Phase 1 default. Alternatives (sentence,
markdown-aware, parent-child, proposition, ...) land in Phase 2 behind the
`ChunkerRegistry`, where a benchmark exists to choose between them —
`docs/retrieval-engineering.md` forbids replacing a chunking strategy
without measuring the one it replaces.
"""

from __future__ import annotations

from ingestion.chunking.base import Chunker
from ingestion.chunking.recursive import CHUNKER_VERSION, RecursiveChunker

__all__ = ["CHUNKER_VERSION", "Chunker", "RecursiveChunker"]
