"""Evaluation metrics.

Retrieval, context, citation, and system metrics are implemented. Answer
correctness and faithfulness are deliberately absent -- they need a judge,
and the only available judge is non-deterministic. See ADR 007 and
`evaluation/generation/base.py`.
"""

from __future__ import annotations

from evaluation.metrics.answers import (
    ContextScores,
    abstention_correct,
    citation_accuracy,
    citation_completeness,
    context_scores,
)
from evaluation.metrics.retrieval import (
    RetrievedItem,
    hit_rate,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    satisfied_expectations,
    unsatisfiable,
)
from evaluation.metrics.system import Percentiles, percentile, summarize, summarize_breakdowns

__all__ = [
    "ContextScores",
    "Percentiles",
    "RetrievedItem",
    "abstention_correct",
    "citation_accuracy",
    "citation_completeness",
    "context_scores",
    "hit_rate",
    "ndcg_at_k",
    "percentile",
    "recall_at_k",
    "reciprocal_rank",
    "satisfied_expectations",
    "summarize",
    "summarize_breakdowns",
    "unsatisfiable",
]
