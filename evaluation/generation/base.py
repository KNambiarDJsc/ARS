"""Judge interface for answer-quality metrics that need one.

Answer Correctness and Faithfulness are in `method.txt`'s metric list and
are **not implemented in Phase 2**. This interface exists so that the gap
is a named, typed hole rather than a silent omission — and so that Phase 6
has something to implement.

The reason for deferring is not effort. Both metrics need a judge, and the
only judge available today is an LLM. That would put a non-deterministic,
network-dependent, silently-versioned component inside the *measuring
instrument*. The consequences compound:

1. Re-running an experiment would produce different numbers with no code
   change, so an experiment report would stop being reproducible — which
   `docs/self-learning.md` lists as a promotion gate in its own right.
2. A model upgrade would shift every historical number at once, making
   long-run comparisons meaningless exactly when they matter most.
3. The judge would be scoring output from a sibling of itself, which is a
   known way to measure agreement rather than correctness.

Phase 6's deterministic verifier checks claims against evidence
mechanically. When it lands it should implement `Judge`, and these two
metrics become reproducible by construction. An LLM judge may still be
worth adding alongside it — clearly labelled, never as the default, and
never as an input to a promotion gate.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from core.schemas.answer import GroundedAnswer
from core.schemas.evidence import EvidencePacket


@dataclass(frozen=True)
class Judgement:
    """A verdict plus the reason for it.

    `supported_claims` / `total_claims` rather than a bare score, because a
    faithfulness number with no denominator cannot be audited, and this
    number is meant to be auditable.
    """

    supported_claims: int
    total_claims: int
    unsupported: tuple[str, ...] = ()
    judge: str = "unknown"
    deterministic: bool = False

    @property
    def faithfulness(self) -> float:
        return self.supported_claims / self.total_claims if self.total_claims else 0.0


class Judge(ABC):
    """Scores an answer against the evidence it claims to rest on."""

    name: str

    @property
    @abstractmethod
    def deterministic(self) -> bool:
        """Whether two runs over identical input give identical verdicts.

        Reported on every judgement and recorded on the experiment result.
        A promotion gate may only consider deterministic judgements; see
        `docs/self-learning.md`.
        """

    @abstractmethod
    async def judge(self, answer: GroundedAnswer, packet: EvidencePacket) -> Judgement:
        """Check every factual claim in `answer` against `packet`."""
