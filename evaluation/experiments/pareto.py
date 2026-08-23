"""Pareto frontiers over quality, latency, and cost.

`method.txt` asks Phase 2 to compare quality vs latency, quality vs cost,
and quality vs compute, and to produce Pareto frontiers rather than a
ranking.

The distinction matters. A single "best configuration" requires someone to
have already decided how many milliseconds a point of recall is worth, and
that exchange rate is not a property of the system — it belongs to the
answer contract, and it differs between a fast-path lookup and a deep
research query. A frontier defers that decision to whoever is actually
making it, and rules out only the configurations that are worse at
*everything*.

A configuration is **dominated** when another is at least as good on every
axis and strictly better on at least one. Dominated configurations can be
dropped without knowing anyone's preferences. What survives is the
frontier, and choosing among the survivors is a judgement call that a
benchmark should present rather than pre-empt.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evaluation.experiments.runner import ExperimentResult


@dataclass(frozen=True)
class Point:
    label: str
    experiment_id: str
    quality: float
    latency_ms: float
    cost_usd: float

    def dominates(self, other: Point) -> bool:
        """True when this point is at least as good everywhere and better
        somewhere. Quality is maximized; latency and cost are minimized."""

        at_least_as_good = (
            self.quality >= other.quality
            and self.latency_ms <= other.latency_ms
            and self.cost_usd <= other.cost_usd
        )
        strictly_better = (
            self.quality > other.quality
            or self.latency_ms < other.latency_ms
            or self.cost_usd < other.cost_usd
        )
        return at_least_as_good and strictly_better


def to_point(result: ExperimentResult, quality_metric: str = "ndcg@10") -> Point:
    return Point(
        label=result.config.name,
        experiment_id=result.experiment_id,
        quality=result.metrics.get(quality_metric, 0.0),
        # p95, not the mean: an answer contract is written in p95, and a
        # configuration that is usually fast and occasionally terrible
        # should not look good here.
        latency_ms=result.latency.get("total_p95_ms", 0.0),
        cost_usd=result.cost_usd or 0.0,
    )


def frontier(points: Sequence[Point]) -> list[Point]:
    """The non-dominated set, best quality first."""

    surviving = [point for point in points if not any(other.dominates(point) for other in points)]
    return sorted(surviving, key=lambda point: (-point.quality, point.latency_ms))


def dominated(points: Sequence[Point]) -> list[Point]:
    """The rest — reported explicitly, with what dominated them.

    A configuration that dropped off the frontier is the most useful thing
    in a comparison report, and silently omitting it makes the frontier
    look like the whole story.
    """

    on_frontier = {point.experiment_id for point in frontier(points)}
    return [point for point in points if point.experiment_id not in on_frontier]


def dominators(point: Point, points: Sequence[Point]) -> list[str]:
    return [other.label for other in points if other.dominates(point)]
