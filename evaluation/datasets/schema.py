"""Benchmark dataset format.

Ground truth is a **document plus a quoted span**, never a chunk ID — see
`docs/decisions/007-benchmark-ground-truth.md`. Chunk IDs in ARIP derive
from content, so they change whenever the chunker changes, which would make
the dataset valid for exactly one chunking configuration and useless for
the benchmark `method.txt` most wants (chunking).

A retrieved chunk *satisfies* an expectation when it comes from the named
document and contains the quoted span. Everything else — Recall@k, MRR,
NDCG@k, Hit Rate, context precision/recall, citation accuracy — is defined
in terms of that one predicate.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field, model_validator

from core.exceptions import ConfigurationError
from core.schemas.common import ARIPModel
from core.schemas.enums import QueryType


def normalize_for_match(text: str) -> str:
    """Collapse whitespace and case for span matching.

    Markdown wraps lines, so a sentence in the source may be split across
    two lines while the same sentence in a chunk is not. Matching on raw
    text would make a correct retrieval look like a miss for a reason that
    has nothing to do with retrieval.
    """

    return " ".join(text.lower().split())


class Expectation(ARIPModel):
    """One thing a correct retrieval must surface.

    `relevance` is graded 1–3 so NDCG measures something Recall does not:
    3 = directly answers the question, 2 = necessary supporting context,
    1 = related and worth surfacing. A flat dataset makes NDCG a relabelled
    Recall.
    """

    source_filename: str
    must_contain: str = Field(min_length=8)
    relevance: int = Field(default=3, ge=1, le=3)
    note: str | None = None

    @property
    def normalized_span(self) -> str:
        return normalize_for_match(self.must_contain)

    def satisfied_by(self, source_uri: str, content: str) -> bool:
        if not source_uri.endswith(self.source_filename):
            return False
        return self.normalized_span in normalize_for_match(content)


class DatasetItem(ARIPModel):
    id: str
    query: str
    expectations: tuple[Expectation, ...] = Field(min_length=1)
    query_type: QueryType = QueryType.UNKNOWN
    # An item nothing in the corpus answers. The correct behaviour is
    # abstention, and a system that answers anyway is hallucinating — which
    # is only measurable if the dataset contains such items on purpose.
    unanswerable: bool = False
    note: str | None = None

    @model_validator(mode="after")
    def _unanswerable_items_expect_nothing(self) -> DatasetItem:
        if self.unanswerable and any(e.relevance > 1 for e in self.expectations):
            raise ValueError(
                f"item {self.id!r} is marked unanswerable but carries a "
                f"relevance>1 expectation; it cannot be both"
            )
        return self

    @property
    def ideal_gains(self) -> list[int]:
        """Relevance grades in descending order — the NDCG denominator."""

        return sorted((e.relevance for e in self.expectations), reverse=True)


class Dataset(ARIPModel):
    """A named, versioned set of items.

    `version` is recorded on every experiment result. A metric compared
    across two dataset versions is not a comparison, and without the version
    stored there is no way to notice that is what happened.
    """

    name: str
    version: str
    description: str = ""
    items: tuple[DatasetItem, ...] = Field(min_length=1)

    @property
    def answerable_items(self) -> tuple[DatasetItem, ...]:
        return tuple(item for item in self.items if not item.unanswerable)

    def __len__(self) -> int:
        return len(self.items)


def load_dataset(path: Path) -> Dataset:
    """Load a dataset from JSON.

    Raises `ConfigurationError` rather than a JSON or validation error, so
    the CLI can report a bad dataset as a bad dataset rather than as a
    stack trace.
    """

    if not path.exists():
        raise ConfigurationError(f"dataset not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"{path} is not valid JSON: {exc}") from exc
    try:
        return Dataset.model_validate(payload)
    except Exception as exc:
        raise ConfigurationError(f"{path} is not a valid dataset: {exc}") from exc


def builtin_dataset_path(name: str = "sample-corpus") -> Path:
    return Path(__file__).resolve().parent / "data" / f"{name}.json"
