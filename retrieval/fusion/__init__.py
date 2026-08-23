"""Fusion strategies. RRF is the default; anything else needs calibration
evidence per docs/retrieval-engineering.md."""

from __future__ import annotations

from retrieval.fusion.rrf import DEFAULT_K, branch_contributions, reciprocal_rank_fusion

__all__ = ["DEFAULT_K", "branch_contributions", "reciprocal_rank_fusion"]
