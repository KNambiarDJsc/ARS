"""Trace recording: what the pipeline decided, stage by stage.

`method.txt` requires that a Phase 1 answer be reconstructable as

    QUERY -> NORMALIZE -> EMBEDDING -> BM25 -> DENSE -> FUSION
          -> RERANKING -> CONTEXT OPTIMIZATION -> GENERATION

The recorder is passed *through* the pipeline rather than wrapped *around*
it, and that is the design decision worth defending. A wrapper can time a
stage; only the stage itself can record why it chose what it chose — which
branch timed out, how many duplicates the optimizer dropped, why reranking
was skipped. Phase 7's evidence-delta engine and the learning ledger both
need the second kind of record, and neither can be recovered from timings
after the fact.

Phase 1 keeps traces in memory and prints them. Persistence and
`arip trace <id>` arrive in Phase 4 with the controllers. What *is*
persisted now is the `LearningTrajectory` — see
`docs/decisions/006-phase-1-stack.md`, decision 6, for why that ordering is
deliberate rather than backwards.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from core.schemas.trace import RetrievalTrace, TraceEvent

# The canonical stage names. Constants rather than string literals at each
# call site, because the trace is an interface: Phase 2's benchmark harness
# and Phase 4's `arip trace` both read these names.
QUERY = "query"
NORMALIZE = "normalize"
EMBEDDING = "embedding"
BM25 = "bm25"
DENSE = "dense"
FUSION = "fusion"
RERANKING = "reranking"
CONTEXT_OPTIMIZATION = "context_optimization"
GENERATION = "generation"

STAGE_ORDER: tuple[str, ...] = (
    QUERY,
    NORMALIZE,
    EMBEDDING,
    BM25,
    DENSE,
    FUSION,
    RERANKING,
    CONTEXT_OPTIMIZATION,
    GENERATION,
)


class TraceRecorder:
    """Accumulates `TraceEvent`s for one request under one `trace_id`."""

    def __init__(
        self,
        trace_id: str,
        query: str,
        tenant_id: str,
        workspace_id: str | None = None,
        index_generation_id: str | None = None,
    ) -> None:
        self.trace_id = trace_id
        self.query = query
        self.tenant_id = tenant_id
        self.workspace_id = workspace_id
        self.index_generation_id = index_generation_id
        self._events: list[TraceEvent] = []
        self._started = time.perf_counter()

    def record(self, event: str, *, latency_ms: float | None = None, **data: Any) -> None:
        self._events.append(
            TraceEvent(
                trace_id=self.trace_id,
                event=event,
                timestamp=datetime.now(UTC),
                latency_ms=latency_ms,
                data=data,
            )
        )

    @contextmanager
    def stage(self, event: str, **data: Any) -> Iterator[dict[str, Any]]:
        """Time a stage and record it, even if it raises.

        The yielded dict is writable: a stage adds to it as it learns
        things, and the whole dict lands in the event. Recording on the way
        out rather than on the way in means the event carries the outcome,
        not just the intent.
        """

        extra: dict[str, Any] = dict(data)
        started = time.perf_counter()
        try:
            yield extra
        except Exception as exc:
            extra["error"] = f"{type(exc).__name__}: {exc}"
            self.record(event, latency_ms=(time.perf_counter() - started) * 1000, **extra)
            raise
        else:
            self.record(event, latency_ms=(time.perf_counter() - started) * 1000, **extra)

    @property
    def events(self) -> tuple[TraceEvent, ...]:
        return tuple(self._events)

    @property
    def total_latency_ms(self) -> float:
        return (time.perf_counter() - self._started) * 1000

    def latency_breakdown(self) -> dict[str, float]:
        """Per-stage milliseconds, summed if a stage ran more than once."""

        breakdown: dict[str, float] = {}
        for event in self._events:
            if event.latency_ms is None:
                continue
            breakdown[event.event] = breakdown.get(event.event, 0.0) + event.latency_ms
        return breakdown

    def to_trace(self) -> RetrievalTrace:
        return RetrievalTrace(
            trace_id=self.trace_id,
            query=self.query,
            tenant_id=self.tenant_id,
            workspace_id=self.workspace_id,
            index_generation_id=self.index_generation_id,
            events=self.events,
            total_latency_ms=self.total_latency_ms,
        )

    def render(self) -> str:
        """The stage arrow `method.txt` asks the trace to show.

        Skipped stages appear as `(skipped)` rather than being omitted. A
        pipeline that ran without reranking and one that has no reranking
        stage at all are different systems, and the trace has to say which.
        """

        seen = {event.event: event for event in self._events}
        parts: list[str] = []
        for stage in STAGE_ORDER:
            event = seen.get(stage)
            if event is None:
                continue
            label = stage.upper().replace("_", " ")
            if event.data.get("skipped"):
                parts.append(f"{label} (skipped)")
            elif event.latency_ms is not None:
                parts.append(f"{label} {event.latency_ms:.0f}ms")
            else:
                parts.append(label)
        return "\n  -> ".join(parts)
