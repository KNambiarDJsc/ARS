"""Benchmark datasets. Ground truth is a span, not a chunk ID (ADR 007)."""

from __future__ import annotations

from evaluation.datasets.schema import (
    Dataset,
    DatasetItem,
    Expectation,
    builtin_dataset_path,
    load_dataset,
    normalize_for_match,
)

__all__ = [
    "Dataset",
    "DatasetItem",
    "Expectation",
    "builtin_dataset_path",
    "load_dataset",
    "normalize_for_match",
]
