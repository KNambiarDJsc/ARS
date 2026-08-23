"""Grounded generation: citations resolved, abstention preferred to guessing."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from agents.generation.citations import resolve
from agents.generation.grounded import GroundedGenerator
from agents.generation.prompts import ABSTENTION_MARKER, build_user_prompt
from core.config import Settings
from core.exceptions import ProviderError
from core.schemas.common import Provenance
from core.schemas.enums import RetrievalMethod
from core.schemas.evidence import EvidenceItem, EvidencePacket
from models.llm.base import LLMProvider

SETTINGS = Settings(llm_provider="extractive")


def _item(index: int) -> EvidenceItem:
    return EvidenceItem(
        id=f"e{index}",
        chunk_id=f"c{index}",
        document_id=f"d{index}",
        source_uri=f"file:///doc{index}.md",
        source_span=f"Section {index} | chars 0-40",
        content=f"Fact number {index} about read latency.",
        score=0.5 + index / 100,
        retrieval_method=RetrievalMethod.HYBRID,
        reranker_score=2.0 + index,
        provenance=Provenance(
            document_id=f"d{index}",
            source_uri=f"file:///doc{index}.md",
            document_version=f"v{index}",
            content_hash=str(index) * 64,
            ingested_at=datetime.now(UTC),
            section_path=f"Section {index}",
            page_start=index,
            char_start=0,
            char_end=40,
        ),
    )


def _packet(count: int = 2) -> EvidencePacket:
    return EvidencePacket(
        trace_id="trace-1",
        query="What is the read latency?",
        items=tuple(_item(i) for i in range(1, count + 1)),
        token_count=42,
    )


class _ScriptedLLM(LLMProvider):
    name = "scripted"
    model = "scripted"

    def __init__(self, reply: str | Exception) -> None:
        self._reply = reply

    async def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
        if isinstance(self._reply, Exception):
            raise self._reply
        return self._reply


# --- citation resolution --------------------------------------------------


def test_markers_resolve_to_full_provenance() -> None:
    packet = _packet()
    resolution = resolve("Latency is fine [E2].", packet)

    citation = resolution.citations[0]
    assert citation.label == "[E2]"
    assert citation.source_uri == "file:///doc2.md"
    assert citation.document_version == "v2"
    assert citation.section_path == "Section 2"
    assert citation.page_start == 2
    assert citation.reranker_score == 4.0


def test_citations_are_ordered_by_first_use_not_by_rank() -> None:
    resolution = resolve("Second first [E2], then [E1], then [E2] again.", _packet())

    assert [c.label for c in resolution.citations] == ["[E2]", "[E1]"]


def test_markers_pointing_at_nothing_are_dropped_and_reported() -> None:
    """A model can cite [E9] when five items were supplied."""

    resolution = resolve("Claim one [E1]. Claim two [E9].", _packet(count=2))

    assert resolution.invalid_markers == (9,)
    assert [c.label for c in resolution.citations] == ["[E1]"]
    assert "[E9]" not in resolution.answer


# --- generation -----------------------------------------------------------


async def test_a_cited_answer_survives_intact() -> None:
    generator = GroundedGenerator(_ScriptedLLM("The latency is 118 ms [E1]."), SETTINGS)

    outcome = await generator.generate(_packet())

    assert outcome.abstained is False
    assert outcome.answer == "The latency is 118 ms [E1]."
    assert len(outcome.citations) == 1
    assert 0.0 < outcome.confidence <= 0.9


async def test_an_empty_packet_abstains_without_calling_the_model() -> None:
    generator = GroundedGenerator(_ScriptedLLM(AssertionError("must not be called")), SETTINGS)

    outcome = await generator.generate(
        EvidencePacket(trace_id="t", query="q", items=(), token_count=0)
    )

    assert outcome.abstained is True
    assert outcome.abstention_reason is not None


async def test_the_abstention_marker_is_honoured() -> None:
    generator = GroundedGenerator(
        _ScriptedLLM(f"{ABSTENTION_MARKER} the evidence covers cost, not latency."), SETTINGS
    )

    outcome = await generator.generate(_packet())

    assert outcome.abstained is True
    assert "cost, not latency" in (outcome.abstention_reason or "")


async def test_an_uncited_answer_is_treated_as_an_abstention() -> None:
    """The failure this whole pipeline exists to prevent."""

    generator = GroundedGenerator(_ScriptedLLM("Latency is roughly 100 ms, I think."), SETTINGS)

    outcome = await generator.generate(_packet())

    assert outcome.abstained is True
    assert outcome.answer == ""
    assert "no citation" in (outcome.abstention_reason or "")


async def test_a_provider_outage_abstains_rather_than_guessing() -> None:
    generator = GroundedGenerator(_ScriptedLLM(ProviderError("503 from upstream")), SETTINGS)

    outcome = await generator.generate(_packet())

    assert outcome.abstained is True
    assert "unavailable" in (outcome.abstention_reason or "")
    assert outcome.confidence == 0.0


async def test_confidence_never_reaches_certainty() -> None:
    """No verifier has run; a number reading as certainty would be a lie."""

    generator = GroundedGenerator(_ScriptedLLM("A [E1]. B [E2]. C [E3]."), SETTINGS)

    outcome = await generator.generate(_packet(count=3))

    assert outcome.confidence <= 0.9


# --- prompt ---------------------------------------------------------------


def test_the_prompt_carries_the_question_and_every_evidence_block() -> None:
    prompt = build_user_prompt(_packet(count=3))

    assert "Question: What is the read latency?" in prompt
    for index in (1, 2, 3):
        assert f"[E{index}] source: file:///doc{index}.md" in prompt
        assert f"Fact number {index}" in prompt


@pytest.mark.parametrize("count", [1, 5])
def test_prompt_blocks_round_trip(count: int) -> None:
    from core.text.evidence_format import parse_blocks

    blocks = parse_blocks(build_user_prompt(_packet(count=count)))

    assert [block.index for block in blocks] == list(range(1, count + 1))
