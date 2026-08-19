"""Trace schemas.

Every final answer must be reconstructable end-to-end from `TraceEvent`s:
normalize -> risk -> contract -> controller -> action -> policy -> retrieval
-> fusion -> rerank -> evidence delta -> verify -> generate. `TraceEvent` is
the atomic structured-log unit; `RetrievalTrace` aggregates them for a
single query under one `trace_id`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import Field

from core.schemas.common import ARIPModel


class TraceEvent(ARIPModel):
    trace_id: str
    event: str
    timestamp: datetime
    latency_ms: float | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class RetrievalTrace(ARIPModel):
    trace_id: str
    query: str
    tenant_id: str
    workspace_id: str | None = None
    index_generation_id: str | None = None
    events: tuple[TraceEvent, ...] = Field(default_factory=tuple)
    total_latency_ms: float | None = None
