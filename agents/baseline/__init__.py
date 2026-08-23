"""The Phase 1 baseline query path.

One fixed route per query, no adaptive behaviour. Phase 4's controllers
(Fast / Adaptive / Deep) replace this; until they exist, this is honest
about being a straight line rather than pretending to choose.
"""

from __future__ import annotations

from agents.baseline.factory import (
    build_ingestion_pipeline,
    build_query_pipeline,
    build_trajectory_store,
)
from agents.baseline.pipeline import BaselineQueryPipeline, QueryOutcome

__all__ = [
    "BaselineQueryPipeline",
    "QueryOutcome",
    "build_ingestion_pipeline",
    "build_query_pipeline",
    "build_trajectory_store",
]
