"""Native Markdown / plain-text parser.

Markdown does not go through Docling, and that is a decision rather than an
omission (`docs/decisions/006-phase-1-stack.md`, decision 2). Docling earns
its cost on formats where structure has to be *inferred* from layout. In
Markdown the structure is already in the bytes: `##` is a heading because
the author said so. Running a layout model over it would add latency and a
failure mode without adding a single fact.

What this does preserve, and what matters downstream:

- the heading tree, including nesting, as `ParsedSection.path`
- character offsets into the original text, so a citation can point at the
  exact span rather than at a re-rendered approximation
- fenced code blocks, which are skipped when looking for headings — a `#`
  comment inside a shell snippet is not a section.
"""

from __future__ import annotations

import re
from pathlib import Path

from core.exceptions import DocumentParsingError
from ingestion.parsers.base import DocumentParser, ParsedDocument, ParsedSection

_ATX_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")

_SUFFIXES = {".md", ".markdown", ".txt", ".text"}
_MIME_BY_SUFFIX = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".text": "text/plain",
}


class MarkdownParser(DocumentParser):
    name = "markdown"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in _SUFFIXES

    def parse(self, path: Path) -> ParsedDocument:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentParsingError(
                f"{path} is not valid UTF-8 text; it may not be a Markdown file"
            ) from exc
        except OSError as exc:
            raise DocumentParsingError(f"could not read {path}: {exc}") from exc

        sections = _split_sections(text)
        title = _title_from(sections, fallback=path.stem)

        return ParsedDocument(
            source_path=path,
            mime_type=_MIME_BY_SUFFIX.get(path.suffix.lower(), "text/plain"),
            text=text,
            sections=sections,
            title=title,
            page_count=None,  # Markdown has no pages. Not "unknown" — absent.
            parser_name=self.name,
            metadata={"heading_count": sum(1 for s in sections if s.title is not None)},
        )


def _split_sections(text: str) -> tuple[ParsedSection, ...]:
    """Walk the document once, emitting a section per heading.

    A section runs from its heading to the next heading of any level — not
    to the next heading of the *same* level. Nesting is expressed by
    `path`/`parent_order`, so a parent section holds only its own prose,
    and parent expansion (Phase 1, step 15) can reassemble the subtree
    without duplicating text at two levels at once.
    """

    lines = text.splitlines(keepends=True)

    # (line_index, level, title, char_offset) for each heading found.
    headings: list[tuple[int, int, str, int]] = []
    offset = 0
    in_fence = False
    for index, line in enumerate(lines):
        if _FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            match = _ATX_HEADING.match(line)
            if match:
                headings.append((index, len(match.group(1)), match.group(2).strip(), offset))
        offset += len(line)

    line_offsets: list[int] = []
    running = 0
    for line in lines:
        line_offsets.append(running)
        running += len(line)
    end_of_text = running

    sections: list[ParsedSection] = []

    # Text before the first heading is a real section (front matter, an
    # abstract, a bare .txt file with no headings at all) and must be
    # retrievable. Dropping it is how a one-paragraph note becomes
    # un-ingestable.
    first_heading_offset = headings[0][3] if headings else end_of_text
    preamble_start, preamble = _trim_span(text, 0, first_heading_offset)
    if preamble:
        sections.append(
            ParsedSection(
                order=0,
                level=0,
                title=None,
                content=preamble,
                char_start=preamble_start,
                char_end=preamble_start + len(preamble),
                path=(),
            )
        )

    # Stack of (level, order, title) for ancestors of the current heading.
    stack: list[tuple[int, int, str]] = []
    for position, (_line_index, level, title, char_start) in enumerate(headings):
        next_line_index = headings[position + 1][0] if position + 1 < len(headings) else len(lines)
        char_end = line_offsets[next_line_index] if next_line_index < len(lines) else end_of_text

        while stack and stack[-1][0] >= level:
            stack.pop()

        order = len(sections)
        parent_order = stack[-1][1] if stack else None
        path = tuple(ancestor_title for _, _, ancestor_title in stack) + (title,)

        # The span starts at the heading line, not after it, so the heading
        # travels with its body — a chunk reading "118 ms" is unretrievable
        # without "Current read-path latency" attached. Taking the span
        # verbatim also keeps `content` an exact substring of `text`, which
        # is what makes a citation offset checkable rather than approximate.
        span_start, content = _trim_span(text, char_start, char_end)

        sections.append(
            ParsedSection(
                order=order,
                level=level,
                title=title,
                content=content,
                char_start=span_start,
                char_end=span_start + len(content),
                parent_order=parent_order,
                path=path,
            )
        )
        stack.append((level, order, title))

    if not sections:
        # An empty or whitespace-only file. One empty section keeps the
        # document representable; the ingest pipeline reports it as
        # producing zero chunks rather than crashing here.
        return ()

    return tuple(sections)


def _trim_span(text: str, start: int, end: int) -> tuple[int, str]:
    """Strip surrounding whitespace while keeping the offset honest.

    Stripping the string without moving `start` is the classic way citation
    offsets drift by a few characters and quietly stop lining up with the
    source they claim to quote.
    """

    raw = text[start:end]
    leading = len(raw) - len(raw.lstrip())
    return start + leading, raw.strip()


def _title_from(sections: tuple[ParsedSection, ...], fallback: str) -> str:
    for section in sections:
        if section.level == 1 and section.title:
            return section.title
    for section in sections:
        if section.title:
            return section.title
    return fallback
