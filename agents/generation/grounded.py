"""The Grounded Generator (BOUNDARY 7).

Takes an `EvidencePacket` and returns an answer with citations, or an
abstention. It never sees retrieval results, never sees the vector store,
and never calls a retriever — its whole input is the packet.

Abstention is a first-class outcome and happens in three ways, all of which
the caller can tell apart:

1. **No evidence at all.** Nothing was retrieved; there is nothing to
   ground an answer in.
2. **The model declined.** It emitted the `INSUFFICIENT EVIDENCE:` marker
   the system prompt asks for.
3. **The model answered but cited nothing.** Treated as an abstention
   rather than an answer, because an uncited claim is exactly the output
   this pipeline exists to prevent — and `GroundedAnswer` will refuse to
   hold it anyway.

Confidence is *not* a verification result. Phase 6 adds a deterministic
verifier and `GroundedAnswer.verification` fills in then. Until it does,
confidence is a retrieval-strength heuristic, and `_confidence` says so at
the point where it is computed rather than in a doc nobody reads next to
the number.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from agents.generation.citations import resolve
from agents.generation.prompts import ABSTENTION_MARKER, SYSTEM_PROMPT, build_user_prompt
from core.config import Settings, get_settings
from core.exceptions import ProviderError
from core.schemas.answer import Citation
from core.schemas.evidence import EvidencePacket
from core.telemetry import get_logger
from models.llm.base import LLMProvider

logger = get_logger(__name__)


@dataclass(frozen=True)
class GenerationOutcome:
    answer: str
    citations: tuple[Citation, ...]
    confidence: float
    abstained: bool
    abstention_reason: str | None
    latency_ms: float
    model: str
    prompt_tokens_estimated: int
    invalid_markers: tuple[int, ...] = ()


class GroundedGenerator:
    def __init__(self, llm: LLMProvider, settings: Settings | None = None) -> None:
        self._llm = llm
        self._settings = settings or get_settings()

    async def generate(self, packet: EvidencePacket) -> GenerationOutcome:
        started = time.perf_counter()

        if not packet.items:
            return GenerationOutcome(
                answer="",
                citations=(),
                confidence=0.0,
                abstained=True,
                abstention_reason="no evidence was retrieved for this query",
                latency_ms=(time.perf_counter() - started) * 1000,
                model=self._llm.model,
                prompt_tokens_estimated=0,
            )

        user_prompt = build_user_prompt(packet)

        try:
            raw = await self._llm.generate(
                SYSTEM_PROMPT,
                user_prompt,
                max_tokens=self._settings.llm_max_tokens,
                temperature=self._settings.llm_temperature,
            )
        except ProviderError as exc:
            # A provider outage must not become a confident wrong answer.
            logger.warning("arip.generate.provider_failed", model=self._llm.model, error=str(exc))
            return GenerationOutcome(
                answer="",
                citations=(),
                confidence=0.0,
                abstained=True,
                abstention_reason=f"the language model was unavailable: {exc}",
                latency_ms=(time.perf_counter() - started) * 1000,
                model=self._llm.model,
                prompt_tokens_estimated=packet.token_count,
            )

        latency_ms = (time.perf_counter() - started) * 1000
        text = raw.strip()

        if text.startswith(ABSTENTION_MARKER):
            reason = text[len(ABSTENTION_MARKER) :].strip() or "the evidence did not answer it"
            return GenerationOutcome(
                answer="",
                citations=(),
                confidence=0.0,
                abstained=True,
                abstention_reason=reason,
                latency_ms=latency_ms,
                model=self._llm.model,
                prompt_tokens_estimated=packet.token_count,
            )

        resolution = resolve(text, packet)
        if resolution.invalid_markers:
            logger.warning(
                "arip.generate.invalid_citation_markers",
                markers=list(resolution.invalid_markers),
                evidence_count=len(packet.items),
            )

        if not resolution.has_citations:
            return GenerationOutcome(
                answer="",
                citations=(),
                confidence=0.0,
                abstained=True,
                abstention_reason=(
                    "the model produced an answer with no citation to the retrieved "
                    "evidence, so it could not be grounded"
                ),
                latency_ms=latency_ms,
                model=self._llm.model,
                prompt_tokens_estimated=packet.token_count,
                invalid_markers=resolution.invalid_markers,
            )

        return GenerationOutcome(
            answer=resolution.answer,
            citations=resolution.citations,
            confidence=_confidence(resolution.citations, len(packet.items)),
            abstained=False,
            abstention_reason=None,
            latency_ms=latency_ms,
            model=self._llm.model,
            prompt_tokens_estimated=packet.token_count,
            invalid_markers=resolution.invalid_markers,
        )


def _confidence(citations: tuple[Citation, ...], evidence_count: int) -> float:
    """A retrieval-strength heuristic, deliberately not a probability.

    It combines two things that are cheap and honest to measure in Phase 1:
    how strongly the cited evidence was ranked, and how much of the
    retrieved evidence the answer actually leaned on. It says nothing about
    whether the answer is *true* — no verifier has run.

    The ceiling is 0.9 for that reason. Certainty is not available from
    retrieval scores alone, and a number that reads as certainty would be
    a lie the interface then has to carry.
    """

    if not citations or evidence_count == 0:
        return 0.0

    scores = [
        citation.reranker_score if citation.reranker_score is not None else citation.retrieval_score
        for citation in citations
    ]
    usable = [score for score in scores if score is not None]
    if usable:
        best = max(usable)
        # Reranker scores are logits (roughly -12..12); fusion scores are
        # small positives. Squash both into 0..1 rather than pretending
        # either is already a probability.
        strength = 1.0 / (1.0 + math.exp(-best)) if best < 50 else 1.0
    else:
        strength = 0.5

    grounding = min(1.0, len(citations) / min(3, evidence_count))
    return round(min(0.9, 0.5 * strength + 0.5 * grounding), 3)
