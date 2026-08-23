"""The wire format for evidence inside a prompt, and its parser.

One module owns both directions. The grounded generator renders an
`EvidencePacket` into this format; the citation parser reads `[E1]` markers
back out of the model's answer; the extractive provider reads the blocks
back in. Three places depending on the same layout is exactly how a format
drifts, so the layout is defined once, here, in `core` where every layer
may depend on it.

The marker syntax is `[E1]`, `[E2]`, … — short, unambiguous in prose, and
unlikely to collide with source text. A model asked to cite `[E3]` produces
something mechanically checkable against the packet, which is what makes
"every claim carries a citation" enforceable rather than aspirational.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

QUESTION_PREFIX = "Question: "
EVIDENCE_HEADER = "Evidence:"

# `[E12]` — the citation marker, in both the prompt and the answer.
CITATION_RE = re.compile(r"\[E(\d+)\]")

_BLOCK_RE = re.compile(
    r"^\[E(?P<index>\d+)\]\s*source:\s*(?P<source>.*?)$\n(?P<body>.*?)(?=^\[E\d+\]|\Z)",
    re.MULTILINE | re.DOTALL,
)


@dataclass(frozen=True)
class EvidenceBlock:
    index: int
    source: str
    text: str


def render_block(index: int, source_uri: str, source_span: str, content: str) -> str:
    """One evidence block, as the model will see it."""

    locator = f"{source_uri} | {source_span}" if source_span else source_uri
    return f"[E{index}] source: {locator}\n{content.strip()}"


def render_evidence(blocks: list[str]) -> str:
    return "\n\n".join(blocks)


def parse_blocks(prompt: str) -> list[EvidenceBlock]:
    """Recover the evidence blocks from a rendered prompt."""

    return [
        EvidenceBlock(
            index=int(match.group("index")),
            source=match.group("source").strip(),
            text=match.group("body").strip(),
        )
        for match in _BLOCK_RE.finditer(prompt)
    ]


def parse_question(prompt: str) -> str:
    for line in prompt.splitlines():
        if line.startswith(QUESTION_PREFIX):
            return line[len(QUESTION_PREFIX) :].strip()
    return ""


def cited_indices(answer: str) -> list[int]:
    """Evidence numbers the answer actually cites, in first-use order.

    Order and deduplication matter: a citation list should read in the
    order the reader meets the claims, not in retrieval-rank order.
    """

    seen: list[int] = []
    for match in CITATION_RE.finditer(answer):
        index = int(match.group(1))
        if index not in seen:
            seen.append(index)
    return seen
