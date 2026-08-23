"""Docling parser for formats whose structure must be inferred.

PDF, DOCX, PPTX, XLSX, HTML, images. `method.txt` mandates Docling, and
this is where it earns its keep: page numbers, reading order, and table
structure in a PDF exist only after a layout model has looked at the page.

The `docling` import lives inside `parse`, not at module scope. Docling
pulls torch and transformers; `import ingestion.parsers` happens in every
unit test and in `arip health`, and none of those should pay a multi-second
model import. The cost is deferred to the first PDF, which is the only
place it buys anything.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.exceptions import DocumentParsingError
from core.telemetry import get_logger
from ingestion.parsers.base import DocumentParser, ParsedDocument, ParsedSection

logger = get_logger(__name__)

_SUFFIXES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".html": "text/html",
    ".htm": "text/html",
    ".adoc": "text/asciidoc",
}

# Docling label names that introduce a new section. Everything else is body
# content belonging to whichever heading preceded it.
_HEADING_LABELS = {"section_header", "title", "page_header"}
_TITLE_LABELS = {"title"}


class DoclingParser(DocumentParser):
    name = "docling"

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in _SUFFIXES

    def parse(self, path: Path) -> ParsedDocument:
        converter = self._converter()
        try:
            result = converter.convert(str(path))
        except Exception as exc:
            raise DocumentParsingError(f"Docling failed to parse {path}: {exc}") from exc

        doc = getattr(result, "document", None)
        if doc is None:
            raise DocumentParsingError(f"Docling returned no document for {path}")

        items = list(_iter_items(doc))
        if not items:
            raise DocumentParsingError(
                f"Docling parsed {path} but produced no text items. If this is a "
                f"scanned PDF, OCR is required and is not enabled."
            )

        text, sections = _assemble(items)
        title = next(
            (item["text"] for item in items if item["label"] in _TITLE_LABELS and item["text"]),
            path.stem,
        )

        return ParsedDocument(
            source_path=path,
            mime_type=_SUFFIXES.get(path.suffix.lower(), "application/octet-stream"),
            text=text,
            sections=sections,
            title=title,
            page_count=_page_count(doc),
            parser_name=self.name,
            metadata={"item_count": len(items)},
        )

    @staticmethod
    def _converter() -> Any:
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as exc:  # pragma: no cover - depends on install extras
            raise DocumentParsingError(
                "docling is not installed, so PDF/DOCX/HTML parsing is unavailable. "
                "Install the project dependencies, or ingest Markdown, which uses "
                "the native parser."
            ) from exc
        return DocumentConverter()


def _iter_items(doc: Any):
    """Yield {text, label, page} for each text-bearing item, in reading order.

    Docling's model classes have moved between minor versions, so this
    reads through duck-typed attribute access rather than importing its
    types. A shape change degrades to "fewer page numbers", not a crash.
    """

    for item, _level in doc.iterate_items():
        text = (getattr(item, "text", "") or "").strip()
        if not text:
            continue
        label = str(getattr(item, "label", "") or "text")
        yield {"text": text, "label": label, "page": _page_of(item)}


def _page_of(item: Any) -> int | None:
    provenance = getattr(item, "prov", None)
    if not provenance:
        return None
    first = provenance[0]
    page = getattr(first, "page_no", None)
    return int(page) if page is not None else None


def _page_count(doc: Any) -> int | None:
    pages = getattr(doc, "pages", None)
    if pages is None:
        return None
    try:
        return len(pages)
    except TypeError:  # pragma: no cover - unexpected Docling shape
        return None


def _assemble(items: list[dict[str, Any]]) -> tuple[str, tuple[ParsedSection, ...]]:
    """Rebuild a linear text with offsets, and a section per heading.

    The text is reconstructed rather than taken from the source bytes,
    because a PDF has no linear text to take. Offsets therefore index into
    *this* reconstruction — which is exactly what a citation needs, since
    the reconstruction is what was chunked, embedded, and retrieved.
    """

    # Build the text first and record where each block landed, so section
    # spans can be sliced out of it verbatim. Assembling content by
    # re-joining blocks would produce a string that is *nearly* a substring
    # of the text — near enough to look right and to make every citation
    # offset wrong by a couple of characters.
    parts: list[str] = []
    starts: list[int] = []
    offset = 0
    for item in items:
        block = item["text"]
        starts.append(offset)
        parts.append(block)
        offset += len(block) + 2  # the "\n\n" that joins blocks
    text = "\n\n".join(parts)

    # Section boundaries: each heading opens one, and the run of items
    # before the first heading is its own untitled section.
    boundaries: list[int] = [
        index for index, item in enumerate(items) if item["label"] in _HEADING_LABELS
    ]
    if not boundaries or boundaries[0] != 0:
        boundaries.insert(0, 0)

    sections: list[ParsedSection] = []
    stack: list[tuple[int, int, str]] = []

    for position, start_index in enumerate(boundaries):
        end_index = boundaries[position + 1] if position + 1 < len(boundaries) else len(items)
        block = items[start_index]
        is_heading = block["label"] in _HEADING_LABELS

        title = block["text"] if is_heading else None
        level = (1 if block["label"] in _TITLE_LABELS else 2) if is_heading else 0

        char_start = starts[start_index]
        char_end = starts[end_index] - 2 if end_index < len(items) else len(text)
        content = text[char_start:char_end].strip()
        if not content:
            continue

        pages = [item["page"] for item in items[start_index:end_index] if item["page"] is not None]

        while stack and stack[-1][0] >= level and level > 0:
            stack.pop()

        order = len(sections)
        parent_order = stack[-1][1] if stack else None
        path = tuple(ancestor for _, _, ancestor in stack)
        if title:
            path = path + (title,)

        sections.append(
            ParsedSection(
                order=order,
                level=level,
                title=title,
                content=content,
                char_start=char_start,
                char_end=char_start + len(content),
                parent_order=parent_order,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
                path=path,
            )
        )
        if title:
            stack.append((level, order, title))

    return text, tuple(sections)
