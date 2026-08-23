"""Experiment configuration — the JSON shape from `method.txt`.

    {
      "dataset": "...", "chunker": "...", "embedding": "...",
      "retriever": "...", "reranker": "...", "controller": "...",
      "parameters": {}
    }

Two additions to that shape, both about reproducibility rather than
convenience:

- **`id` is derived from the content, not assigned.** Two runs of the same
  configuration produce the same experiment ID, so re-running is visibly a
  re-run rather than a new experiment that happens to look similar. A
  changed parameter produces a different ID automatically, which is the
  property that stops a report silently comparing two different setups.
- **Component *versions* are resolved at run time and stored with the
  result**, not just the names. `chunker: "recursive"` is a name; what was
  actually measured is `recursive/1/512/64`, and only the second is enough
  to reproduce a number.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import Field

from core.exceptions import ConfigurationError
from core.provenance import content_hash_text
from core.schemas.common import ARIPModel


class ExperimentConfig(ARIPModel):
    name: str
    dataset: str = "sample-corpus"
    chunker: str = "recursive"
    embedding: str = "hashing"
    retriever: str = "hybrid"
    reranker: str | None = None
    controller: str = "baseline"
    parameters: dict[str, Any] = Field(default_factory=dict)
    description: str = ""

    @property
    def id(self) -> str:
        """Stable hash of everything that affects the measurement.

        `name` and `description` are excluded on purpose: renaming an
        experiment must not make it look like a different one.
        """

        payload = json.dumps(
            {
                "dataset": self.dataset,
                "chunker": self.chunker,
                "embedding": self.embedding,
                "retriever": self.retriever,
                "reranker": self.reranker,
                "controller": self.controller,
                "parameters": self.parameters,
            },
            sort_keys=True,
        )
        return content_hash_text(payload)[:16]

    @property
    def label(self) -> str:
        """Short human-readable identity for report tables."""

        parts = [self.retriever]
        if self.reranker:
            parts.append(f"+{self.reranker}")
        return " ".join(parts)


class ExperimentSuite(ARIPModel):
    """A set of configurations to run and compare in one go."""

    name: str
    description: str = ""
    experiments: tuple[ExperimentConfig, ...] = Field(min_length=1)


def load_suite(path: Path) -> ExperimentSuite:
    if not path.exists():
        raise ConfigurationError(f"experiment config not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"{path} is not valid JSON: {exc}") from exc

    # A single experiment object is accepted as well as a suite — the
    # common case is running one configuration, and requiring it to be
    # wrapped in a list is friction with no benefit.
    try:
        if "experiments" in payload:
            return ExperimentSuite.model_validate(payload)
        config = ExperimentConfig.model_validate(payload)
        return ExperimentSuite(name=config.name, experiments=(config,))
    except Exception as exc:
        raise ConfigurationError(f"{path} is not a valid experiment config: {exc}") from exc


def baseline_suite() -> ExperimentSuite:
    """The B0-B4 comparison `method.txt` asks Phase 2 to produce.

    B5 (graph) and B6 (temporal) need Phase 8 retrievers; B7 and B8 (fixed
    and adaptive agentic) need the Phase 4 controllers and the Phase 7 delta
    engine. Registering them now with nothing behind them would produce
    numbers that look like results, so they are absent until they are real.
    """

    return ExperimentSuite(
        name="baselines",
        description="B1-B4 from method.txt. B5-B8 need Phases 4, 7, and 8.",
        experiments=(
            ExperimentConfig(
                name="B1-bm25",
                retriever="bm25",
                description="Lexical only. The floor, and surprisingly hard to beat on exact-match queries.",
            ),
            ExperimentConfig(
                name="B2-dense",
                retriever="dense",
                description="Vector only. Should win on paraphrase, lose on identifiers.",
            ),
            ExperimentConfig(
                name="B3-hybrid",
                retriever="hybrid",
                description="Both branches, RRF fused. The Phase 1 default.",
            ),
            ExperimentConfig(
                name="B4-hybrid-rerank",
                retriever="hybrid",
                reranker="cross_encoder",
                description="Hybrid plus cross-encoder reranking of the shortlist.",
            ),
        ),
    )
