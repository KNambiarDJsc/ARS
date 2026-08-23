"""Document parsers and the resolver that picks one per file.

Resolution is by extension, first match wins, Markdown before Docling. See
`docs/decisions/006-phase-1-stack.md`, decision 2, for why Markdown does
not go through Docling.
"""

from __future__ import annotations

from pathlib import Path

from core.exceptions import DocumentParsingError
from ingestion.parsers.base import (
    PARSER_VERSION,
    DocumentParser,
    ParsedDocument,
    ParsedSection,
)
from ingestion.parsers.docling_parser import DoclingParser
from ingestion.parsers.markdown import MarkdownParser

__all__ = [
    "PARSER_VERSION",
    "DoclingParser",
    "DocumentParser",
    "MarkdownParser",
    "ParsedDocument",
    "ParsedSection",
    "resolve_parser",
    "supported_suffixes",
]

_PARSERS: tuple[DocumentParser, ...] = (MarkdownParser(), DoclingParser())


def resolve_parser(path: Path) -> DocumentParser:
    for parser in _PARSERS:
        if parser.supports(path):
            return parser
    raise DocumentParsingError(
        f"no parser handles {path.suffix or '(no extension)'} ({path}). "
        f"Supported: {', '.join(sorted(supported_suffixes()))}"
    )


def supported_suffixes() -> set[str]:
    from ingestion.parsers.docling_parser import _SUFFIXES as docling_suffixes
    from ingestion.parsers.markdown import _SUFFIXES as markdown_suffixes

    return set(markdown_suffixes) | set(docling_suffixes)
