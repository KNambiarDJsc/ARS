"""Context optimization and evidence packet assembly (BOUNDARY 7)."""

from __future__ import annotations

from retrieval.context.evidence import source_span, to_evidence_items, to_packet
from retrieval.context.optimizer import OptimizedContext, optimize

__all__ = [
    "OptimizedContext",
    "optimize",
    "source_span",
    "to_evidence_items",
    "to_packet",
]
