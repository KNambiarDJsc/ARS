"""Document parsing interface and the structure parsers produce.

`method.txt` (DOCUMENT PARSING): "Do NOT flatten documents immediately into
plain text. Preserve document structure, sections, headings, paragraphs."

That instruction is why parsing returns a `ParsedDocument` rather than a
string. Everything downstream — section-aware chunking, `section_path` in a
citation, page provenance — depends on structure that only exists at parse
time. A parser that returns text has thrown away information no later stage
can reconstruct.

These are ingestion-internal value objects, deliberately not
`core.schemas` types: a parser has no idea which tenant is ingesting, when,
or under what access scope, so it must not be able to fill in `Provenance`
or `AccessScope`. Normalization does that, with the facts to do it
correctly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Bumped whenever a parser change would alter the sections or offsets
# produced from unchanged input. Recorded on every chunk, so a benchmark
# can attribute a retrieval regression to a parser change.
PARSER_VERSION = "1"


@dataclass(frozen=True)
class ParsedSection:
    """One structural unit of a document, with its position preserved.

    `char_start`/`char_end` index into `ParsedDocument.text`, not into the
    section's own content. They are what makes a citation point at a span
    of the source rather than at a paraphrase of it.
    """

    order: int
    level: int
    title: str | None
    content: str
    char_start: int
    char_end: int
    parent_order: int | None = None
    page_start: int | None = None
    page_end: int | None = None
    path: tuple[str, ...] = field(default_factory=tuple)

    @property
    def section_path(self) -> str | None:
        """Human-readable breadcrumb, e.g. `Results > Latency`."""

        return " > ".join(self.path) if self.path else None


@dataclass(frozen=True)
class ParsedDocument:
    source_path: Path
    mime_type: str
    text: str
    sections: tuple[ParsedSection, ...]
    title: str | None = None
    page_count: int | None = None
    parser_name: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def parser_version(self) -> str:
        return f"{self.parser_name}/{PARSER_VERSION}"


class DocumentParser(ABC):
    """Parses one file into structure. Stateless and side-effect free."""

    name: str

    @abstractmethod
    def supports(self, path: Path) -> bool:
        """Whether this parser handles `path`, by extension or sniffing."""

    @abstractmethod
    def parse(self, path: Path) -> ParsedDocument:
        """Parse `path`. Raises `DocumentParsingError` on failure — never
        returns an empty document, which downstream code cannot distinguish
        from a genuinely empty file."""
