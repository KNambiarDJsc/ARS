"""Persisting experiment results.

`method.txt` requires an experiment to store its configuration, dataset
version, model versions, metrics, latency, cost, errors, and timestamp. All
of it lands here, and the reason is the promotion gates in
`docs/self-learning.md`: reproducibility is a gate in its own right, and a
result that cannot name the dataset version and component versions it was
produced under cannot pass it.

Per-item detail is stored too, trimmed to what a later analysis needs. The
full answers and evidence are not: they would make the table enormous, and
the trace they came from is reconstructable from the configuration.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.provenance import content_hash_text, new_trace_id
from evaluation.experiments.runner import ExperimentResult
from storage.database.models import EvaluationResultORM, ExperimentORM


def save(session: Session, result: ExperimentResult) -> str:
    """Persist one run. Returns the evaluation result ID."""

    config = result.config

    # The experiment row is keyed by configuration hash, so re-running
    # updates it in place rather than growing a pile of near-duplicates.
    # Two configs that differ only in `name` therefore share a row, and the
    # most recently used name wins. That is intended: they are the same
    # experiment, and treating them as two would invite comparing a
    # configuration against itself.
    session.merge(
        ExperimentORM(
            id=config.id,
            name=config.name,
            dataset=config.dataset,
            chunker=config.chunker,
            embedding=config.embedding,
            retriever=config.retriever,
            reranker=config.reranker,
            controller=config.controller,
            parameters=dict(config.parameters),
            description=config.description or None,
            created_at=result.started_at,
        )
    )

    # The result row is new every time. Overwriting the previous numbers
    # would destroy the only evidence that something regressed.
    result_id = content_hash_text(f"{config.id}\x00{result.started_at.isoformat()}")[:16]
    session.add(
        EvaluationResultORM(
            id=result_id,
            experiment_id=config.id,
            dataset_name=result.dataset_name,
            dataset_version=result.dataset_version,
            component_versions=dict(result.component_versions),
            metrics=dict(result.metrics),
            latency_ms=dict(result.latency),
            failure_counts=dict(result.failure_counts),
            per_item=[
                {
                    "item_id": item.item_id,
                    "metrics": item.metrics,
                    "failure_labels": [label.value for label in item.failure_labels],
                    "abstained": item.answer.abstained,
                    "citations": len(item.answer.citations),
                    "latency_ms": item.latency_ms,
                }
                for item in result.items
            ],
            item_count=len(result.items),
            unsatisfiable_expectations=result.unsatisfiable_expectations,
            cost_usd=result.cost_usd,
            duration_ms=result.duration_ms,
            created_at=result.started_at,
        )
    )
    session.flush()
    return result_id


def latest_results(session: Session, limit: int = 20) -> list[EvaluationResultORM]:
    """Most recent runs, newest first, one per experiment.

    Deduplicated by experiment so `arip experiment compare` shows the
    current state of each configuration rather than the same configuration
    five times because it was re-run five times.
    """

    stmt = select(EvaluationResultORM).order_by(EvaluationResultORM.created_at.desc())
    seen: set[str] = set()
    rows: list[EvaluationResultORM] = []
    for row in session.execute(stmt).scalars():
        if row.experiment_id in seen:
            continue
        seen.add(row.experiment_id)
        rows.append(row)
        if len(rows) >= limit:
            break
    return rows


def history(session: Session, experiment_id: str) -> list[EvaluationResultORM]:
    """Every run of one configuration, oldest first — the regression view."""

    stmt = (
        select(EvaluationResultORM)
        .where(EvaluationResultORM.experiment_id == experiment_id)
        .order_by(EvaluationResultORM.created_at)
    )
    return list(session.execute(stmt).scalars())


def experiments_by_id(session: Session, ids: list[str]) -> dict[str, ExperimentORM]:
    if not ids:
        return {}
    stmt = select(ExperimentORM).where(ExperimentORM.id.in_(ids))
    return {row.id: row for row in session.execute(stmt).scalars()}


def new_run_id() -> str:
    return new_trace_id()


def utcnow() -> datetime:
    return datetime.now(UTC)
