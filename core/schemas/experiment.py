"""Retrieval-laboratory schemas: experiments, evaluation results, and index
generations (the immutable, atomically-published build/validate/benchmark
units — never destructively mutate the serving index).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import Field

from core.schemas.common import ARIPModel
from core.schemas.enums import FailureLabel


class IndexGenerationStatus(StrEnum):
    BUILDING = "building"
    VALIDATING = "validating"
    BENCHMARKING = "benchmarking"
    PUBLISHED = "published"
    FAILED = "failed"


class IndexGeneration(ARIPModel):
    id: str
    created_at: datetime
    status: IndexGenerationStatus
    chunker_version: str | None = None
    embedding_version: str | None = None
    parser_version: str | None = None
    notes: str | None = None


class Experiment(ARIPModel):
    id: str
    dataset: str
    chunker: str | None = None
    embedding: str | None = None
    retriever: str | None = None
    reranker: str | None = None
    controller: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class EvaluationResult(ARIPModel):
    experiment_id: str
    metrics: dict[str, float] = Field(default_factory=dict)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    cost_usd: float | None = None
    failure_labels: tuple[FailureLabel, ...] = Field(default_factory=tuple)
    created_at: datetime
