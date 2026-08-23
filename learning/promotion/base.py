"""PromotionGateEvaluator interface — the gates between shadow and live.

Each evaluator answers exactly one gate for one candidate policy against
its baseline, on a fixed evaluation suite. Gates are independent and all
must pass: a candidate that wins on quality while breaching the latency
budget is rejected, never averaged into an acceptable score.

`PromotionReport.approved` is derived from the collected results, so the
promotion path cannot be talked into a yes by a component that merely
believes it should be promoted.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.schemas.enums import PromotionGate
from core.schemas.learning import LearnedPolicy, PromotionGateResult


class PromotionGateEvaluator(ABC):
    gate: PromotionGate

    @abstractmethod
    async def evaluate(
        self,
        candidate: LearnedPolicy,
        baseline: LearnedPolicy | None,
        evaluation_suite_version: str,
    ) -> PromotionGateResult:
        """Judge one gate.

        A gate that cannot be evaluated (missing baseline, missing suite,
        insufficient sample size) must return `passed=False` with the reason
        in `detail` — never `passed=True` by default.
        """
