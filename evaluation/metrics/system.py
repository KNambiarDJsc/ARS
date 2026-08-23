"""Latency and cost aggregation.

Percentiles rather than means, because `method.txt`'s answer contracts are
written in p95 and p99 and a mean hides exactly the tail they bound. On the
small datasets Phase 2 starts with, p99 over twelve queries is the slowest
query and should be read as such — `Percentiles.sample_size` is reported
alongside so nobody quotes a p99 drawn from a handful of runs as though it
were stable.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Percentiles:
    p50: float
    p95: float
    p99: float
    mean: float
    max: float
    sample_size: int

    def as_dict(self, prefix: str = "") -> dict[str, float]:
        return {
            f"{prefix}p50_ms": self.p50,
            f"{prefix}p95_ms": self.p95,
            f"{prefix}p99_ms": self.p99,
            f"{prefix}mean_ms": self.mean,
            f"{prefix}max_ms": self.max,
        }


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile.

    Nearest-rank rather than interpolated: an interpolated p95 over twelve
    samples reports a latency no request actually had, which is a strange
    thing to hold a system to.
    """

    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def summarize(values: Sequence[float]) -> Percentiles:
    if not values:
        return Percentiles(0.0, 0.0, 0.0, 0.0, 0.0, 0)
    return Percentiles(
        p50=percentile(values, 50),
        p95=percentile(values, 95),
        p99=percentile(values, 99),
        mean=sum(values) / len(values),
        max=max(values),
        sample_size=len(values),
    )


def summarize_breakdowns(breakdowns: Sequence[dict[str, float]]) -> dict[str, Percentiles]:
    """Per-component percentiles across a run.

    A component missing from one query's breakdown means it did not run
    (reranking skipped, dense timed out). It is excluded from that
    component's samples rather than counted as 0.0 — averaging in a zero
    for a stage that never executed makes a skipped reranker look fast
    instead of absent.
    """

    components: dict[str, list[float]] = {}
    for breakdown in breakdowns:
        for name, value in breakdown.items():
            components.setdefault(name, []).append(value)
    return {name: summarize(values) for name, values in sorted(components.items())}
