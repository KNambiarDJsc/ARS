"""MarkdownParser: structure preserved, offsets honest."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.exceptions import DocumentParsingError
from ingestion.parsers.markdown import MarkdownParser

DOC = """# Title

Intro paragraph.

## Results

The p95 read latency is 118 ms.

### Latency detail

Measured over fourteen days.

## Cost

Costs fell 37%.
"""


def _parse(tmp_path: Path, text: str, name: str = "doc.md"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return MarkdownParser().parse(path)


def test_heading_tree_is_preserved(tmp_path: Path) -> None:
    parsed = _parse(tmp_path, DOC)
    paths = [section.section_path for section in parsed.sections]

    assert paths == [
        "Title",
        "Title > Results",
        "Title > Results > Latency detail",
        "Title > Cost",
    ]


def test_nesting_is_by_parent_not_by_level(tmp_path: Path) -> None:
    parsed = _parse(tmp_path, DOC)
    by_title = {section.title: section for section in parsed.sections}

    assert by_title["Results"].parent_order == by_title["Title"].order
    assert by_title["Latency detail"].parent_order == by_title["Results"].order
    # `Cost` is a sibling of `Results`, so it must not inherit the deeper
    # heading's parent just because it followed it in the document.
    assert by_title["Cost"].parent_order == by_title["Title"].order


def test_section_content_is_an_exact_substring_at_its_offsets(tmp_path: Path) -> None:
    """The property every citation downstream depends on."""

    parsed = _parse(tmp_path, DOC)

    for section in parsed.sections:
        assert parsed.text[section.char_start : section.char_end] == section.content


def test_heading_text_travels_with_its_body(tmp_path: Path) -> None:
    parsed = _parse(tmp_path, DOC)
    results = next(s for s in parsed.sections if s.title == "Results")

    # "118 ms" alone is unretrievable; the heading is what makes it findable.
    assert "Results" in results.content
    assert "118 ms" in results.content


def test_headings_inside_fenced_code_are_not_sections(tmp_path: Path) -> None:
    text = "# Real\n\n```sh\n# not a heading\necho hi\n```\n\n## Also real\n\nbody\n"
    parsed = _parse(tmp_path, text)

    assert [section.title for section in parsed.sections] == ["Real", "Also real"]


def test_text_before_the_first_heading_is_kept(tmp_path: Path) -> None:
    parsed = _parse(tmp_path, "Just a note, no headings at all.\n")

    assert len(parsed.sections) == 1
    assert parsed.sections[0].title is None
    assert "Just a note" in parsed.sections[0].content


def test_plain_text_files_are_supported(tmp_path: Path) -> None:
    parser = MarkdownParser()
    assert parser.supports(tmp_path / "notes.txt")
    assert not parser.supports(tmp_path / "report.pdf")


def test_non_utf8_input_fails_loudly(tmp_path: Path) -> None:
    path = tmp_path / "bad.md"
    path.write_bytes(b"\xff\xfe\x00binary")

    with pytest.raises(DocumentParsingError):
        MarkdownParser().parse(path)
