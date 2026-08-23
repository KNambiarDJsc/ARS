"""The Retrieval Laboratory, end to end over the real corpus.

Runs actual experiments through the actual query pipeline — the same code
path `arip query` uses. A laboratory that measures a separate
evaluation-only pipeline measures the evaluation-only pipeline.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.baseline import build_ingestion_pipeline
from core.schemas.common import AccessScope
from evaluation.datasets import builtin_dataset_path, load_dataset
from evaluation.experiments import ExperimentConfig, ExperimentRunner, store
from evaluation.experiments.reports import render
from storage.database.base import get_session_factory

SAMPLE_DATA = Path(__file__).resolve().parents[2] / "sample_data"
ACCESS = AccessScope(tenant_id="default")


async def _corpus(settings):
    session = get_session_factory(settings)()
    await build_ingestion_pipeline(session, settings).ingest(SAMPLE_DATA, ACCESS)
    session.commit()
    return session


@pytest.fixture
def dataset():
    return load_dataset(builtin_dataset_path())


async def test_an_experiment_scores_the_real_corpus(offline_settings, dataset) -> None:
    session = await _corpus(offline_settings)
    try:
        runner = ExperimentRunner(session, ACCESS, offline_settings)
        result = await runner.run(ExperimentConfig(name="hybrid", retriever="hybrid"), dataset)

        assert len(result.items) == len(dataset)
        assert result.answerable_items == len(dataset.answerable_items)
        # The corpus genuinely contains every span, so a working pipeline
        # finds them. A regression here means retrieval broke, not that the
        # dataset is hard.
        assert result.metrics["recall@10"] == pytest.approx(1.0)
        assert 0.0 < result.metrics["ndcg@10"] <= 1.0
    finally:
        session.close()


async def test_retrieval_metrics_exclude_unanswerable_items(offline_settings, dataset) -> None:
    """An unanswerable item has nothing to retrieve. Averaging it in would
    cap Recall below 1.0 forever, by an amount that depends on how many
    such items the dataset happens to hold."""

    session = await _corpus(offline_settings)
    try:
        result = await ExperimentRunner(session, ACCESS, offline_settings).run(
            ExperimentConfig(name="hybrid"), dataset
        )

        assert result.answerable_items < len(result.items)
        assert result.metrics["recall@10"] == pytest.approx(1.0)
        # Abstention is the opposite case: only meaningful with both kinds
        # of item present, so it is averaged over all of them.
        assert result.metrics["abstention_correct"] == pytest.approx(1.0)
    finally:
        session.close()


async def test_every_shipped_span_is_reachable_after_chunking(offline_settings, dataset) -> None:
    """ADR 007's accepted failure mode, checked rather than assumed: a
    chunker that splits a ground-truth span makes a correct retrieval
    unscoreable."""

    session = await _corpus(offline_settings)
    try:
        result = await ExperimentRunner(session, ACCESS, offline_settings).run(
            ExperimentConfig(name="hybrid"), dataset
        )

        assert result.unsatisfiable_expectations == 0
    finally:
        session.close()


async def test_configurations_are_comparable_and_versions_recorded(
    offline_settings, dataset
) -> None:
    session = await _corpus(offline_settings)
    try:
        runner = ExperimentRunner(session, ACCESS, offline_settings)
        bm25 = await runner.run(ExperimentConfig(name="bm25", retriever="bm25"), dataset)
        hybrid = await runner.run(ExperimentConfig(name="hybrid", retriever="hybrid"), dataset)

        assert bm25.component_versions["retriever"] == "bm25"
        assert hybrid.component_versions["retriever"] == "bm25+dense"
        # A name is not enough to reproduce a number.
        assert bm25.component_versions["chunker"].startswith("recursive/")
        assert bm25.experiment_id != hybrid.experiment_id
    finally:
        session.close()


async def test_a_single_branch_experiment_really_runs_one_branch(offline_settings, dataset) -> None:
    """Branch selection is a constructor argument, so an experiment cannot
    accidentally measure the default configuration."""

    session = await _corpus(offline_settings)
    try:
        result = await ExperimentRunner(session, ACCESS, offline_settings).run(
            ExperimentConfig(name="bm25-only", retriever="bm25"), dataset
        )

        methods = {
            summary.retrieval_method.value
            for item in result.items
            for summary in item.answer.retrieval_summary
        }
        assert methods == {"bm25"}
    finally:
        session.close()


async def test_results_persist_with_their_dataset_and_component_versions(
    offline_settings, dataset
) -> None:
    """Reproducibility is a promotion gate in docs/self-learning.md, and
    these columns are what make it checkable."""

    session = await _corpus(offline_settings)
    try:
        result = await ExperimentRunner(session, ACCESS, offline_settings).run(
            ExperimentConfig(name="hybrid"), dataset
        )
        result_id = store.save(session, result)
        session.commit()

        rows = store.latest_results(session)
        assert [row.id for row in rows] == [result_id]

        row = rows[0]
        assert row.dataset_name == dataset.name
        assert row.dataset_version == dataset.version
        assert row.component_versions["embedding"].startswith("hashing/")
        assert row.item_count == len(dataset)
        assert len(row.per_item) == len(dataset)
    finally:
        session.close()


async def test_rerunning_a_configuration_keeps_both_results(offline_settings, dataset) -> None:
    """Overwriting the previous numbers would destroy the only evidence
    that something regressed."""

    session = await _corpus(offline_settings)
    try:
        runner = ExperimentRunner(session, ACCESS, offline_settings)
        config = ExperimentConfig(name="hybrid")

        first = store.save(session, await runner.run(config, dataset))
        second = store.save(session, await runner.run(config, dataset))
        session.commit()

        assert first != second
        assert len(store.history(session, config.id)) == 2
        # ...but only one experiment row, because it is the same config.
        assert len(store.latest_results(session)) == 1
    finally:
        session.close()


async def test_the_report_names_the_versions_that_produced_the_numbers(
    offline_settings, dataset
) -> None:
    session = await _corpus(offline_settings)
    try:
        runner = ExperimentRunner(session, ACCESS, offline_settings)
        results = [
            await runner.run(ExperimentConfig(name="B1-bm25", retriever="bm25"), dataset),
            await runner.run(ExperimentConfig(name="B3-hybrid", retriever="hybrid"), dataset),
        ]

        report = render(results, suite_name="baselines")

        assert "# Experiment report: baselines" in report
        assert "sample-corpus" in report
        assert "## Pareto frontier" in report
        assert "recursive/" in report
        assert "B1-bm25" in report and "B3-hybrid" in report
    finally:
        session.close()


async def test_a_skipped_configuration_is_named_in_the_report(offline_settings, dataset) -> None:
    """A table with three rows where four were requested invites the reader
    to conclude the fourth lost."""

    session = await _corpus(offline_settings)
    try:
        result = await ExperimentRunner(session, ACCESS, offline_settings).run(
            ExperimentConfig(name="B1-bm25", retriever="bm25"), dataset
        )
        report = render(
            [result],
            suite_name="baselines",
            skipped=[("B4-hybrid-rerank", "sentence-transformers not installed")],
        )

        assert "Not run" in report
        assert "B4-hybrid-rerank" in report
        assert "not the same as having lost" in report
    finally:
        session.close()
