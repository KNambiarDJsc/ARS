"""Experiment config identity, Pareto domination, failure labelling, and
the shipped dataset.
"""

from __future__ import annotations

import pytest

from core.exceptions import ConfigurationError
from core.schemas.answer import Citation, GroundedAnswer, LatencyBreakdown
from core.schemas.enums import FailureLabel, RetrievalMethod
from evaluation.datasets import builtin_dataset_path, load_dataset, normalize_for_match
from evaluation.experiments.config import ExperimentConfig, baseline_suite
from evaluation.experiments.pareto import Point, dominated, frontier
from evaluation.failure_analysis.labeler import label_failures, summarize_labels
from evaluation.metrics.retrieval import RetrievedItem

# --- experiment identity --------------------------------------------------


def test_the_same_configuration_has_the_same_id() -> None:
    """Re-running must be visibly a re-run, not a new experiment that
    happens to look similar."""

    a = ExperimentConfig(name="one", retriever="hybrid")
    b = ExperimentConfig(name="one", retriever="hybrid")

    assert a.id == b.id


def test_renaming_does_not_change_the_id() -> None:
    a = ExperimentConfig(name="B3-hybrid", retriever="hybrid")
    b = ExperimentConfig(name="hybrid-renamed", description="different words", retriever="hybrid")

    assert a.id == b.id


def test_changing_any_measured_parameter_changes_the_id() -> None:
    """The property that stops a report silently comparing two setups."""

    base = ExperimentConfig(name="x", retriever="hybrid")

    assert base.id != ExperimentConfig(name="x", retriever="bm25").id
    assert base.id != ExperimentConfig(name="x", retriever="hybrid", reranker="voyage").id
    assert base.id != ExperimentConfig(name="x", retriever="hybrid", parameters={"rrf_k": 20}).id


def test_the_baseline_suite_covers_b1_to_b4() -> None:
    suite = baseline_suite()
    names = [config.name for config in suite.experiments]

    assert names == ["B1-bm25", "B2-dense", "B3-hybrid", "B4-hybrid-rerank"]
    # B5-B8 need Phases 4, 7, and 8. Registering them with nothing behind
    # them would produce numbers that look like results.
    assert not any("B5" in name or "B8" in name for name in names)


# --- Pareto ---------------------------------------------------------------


def _point(label: str, quality: float, latency: float, cost: float = 0.0) -> Point:
    return Point(
        label=label, experiment_id=label, quality=quality, latency_ms=latency, cost_usd=cost
    )


def test_a_strictly_worse_configuration_is_dominated() -> None:
    good = _point("good", quality=0.9, latency=100)
    bad = _point("bad", quality=0.8, latency=200)

    assert good.dominates(bad)
    assert not bad.dominates(good)


def test_a_trade_off_is_not_domination() -> None:
    """Better quality at higher latency is a choice, not a loss."""

    slow_good = _point("slow", quality=0.9, latency=500)
    fast_worse = _point("fast", quality=0.8, latency=50)

    assert not slow_good.dominates(fast_worse)
    assert not fast_worse.dominates(slow_good)
    assert {p.label for p in frontier([slow_good, fast_worse])} == {"slow", "fast"}


def test_identical_points_do_not_dominate_each_other() -> None:
    a = _point("a", quality=0.9, latency=100)
    b = _point("b", quality=0.9, latency=100)

    assert not a.dominates(b)
    assert len(frontier([a, b])) == 2


def test_dominated_configurations_are_reported_not_dropped() -> None:
    points = [_point("good", 0.9, 100), _point("bad", 0.8, 200)]

    assert [p.label for p in dominated(points)] == ["bad"]


# --- failure labelling ----------------------------------------------------


def _answer(*, abstained: bool, cites: list[str]) -> GroundedAnswer:
    citations = tuple(
        Citation(
            evidence_id=f"e{i}",
            chunk_id=f"c{i}",
            document_id=f"d{i}",
            source_uri=f"file:///corpus/{name}",
            source_span="span",
            label=f"[E{i + 1}]",
            document_version="v1",
            content_hash="0" * 64,
            retrieval_method=RetrievalMethod.HYBRID,
            retrieval_score=0.5,
        )
        for i, name in enumerate(cites)
    )
    return GroundedAnswer(
        trace_id="t",
        query="q",
        answer="" if abstained else "an answer [E1]",
        citations=() if abstained else citations,
        confidence=0.0 if abstained else 0.7,
        abstained=abstained,
        abstention_reason="nothing found" if abstained else None,
        latency=LatencyBreakdown(total_ms=1.0),
    )


def _dataset_item(unanswerable: bool = False):
    from evaluation.datasets.schema import DatasetItem, Expectation

    return DatasetItem(
        id="t",
        query="q",
        unanswerable=unanswerable,
        expectations=(
            Expectation(
                source_filename="doc.md",
                must_contain="the important fact",
                relevance=1 if unanswerable else 3,
            ),
        ),
    )


def _found() -> list[RetrievedItem]:
    return [RetrievedItem("file:///corpus/doc.md", "prose the important fact prose", 1)]


def test_a_correct_abstention_is_not_labelled_a_failure() -> None:
    labels = label_failures(
        _dataset_item(unanswerable=True),
        retrieved=[],
        packet=[],
        answer=_answer(abstained=True, cites=[]),
    )

    assert labels == ()


def test_answering_an_unanswerable_query_is_a_hallucination() -> None:
    labels = label_failures(
        _dataset_item(unanswerable=True),
        retrieved=_found(),
        packet=_found(),
        answer=_answer(abstained=False, cites=["doc.md"]),
    )

    assert labels == (FailureLabel.HALLUCINATION,)


def test_retrieving_nothing_relevant_is_a_missing_chunk() -> None:
    labels = label_failures(
        _dataset_item(),
        retrieved=[RetrievedItem("file:///corpus/doc.md", "unrelated", 1)],
        packet=[],
        answer=_answer(abstained=True, cites=[]),
    )

    assert FailureLabel.MISSING_CHUNK in labels


def test_a_span_the_chunker_destroyed_is_a_wrong_chunk_not_a_missing_one() -> None:
    """Different fix: the chunker mangled it, no retriever could have won."""

    labels = label_failures(
        _dataset_item(),
        retrieved=[RetrievedItem("file:///corpus/doc.md", "unrelated", 1)],
        packet=[],
        answer=_answer(abstained=True, cites=[]),
        unsatisfiable_count=1,
    )

    assert FailureLabel.WRONG_CHUNK in labels


def test_evidence_found_then_dropped_is_context_loss() -> None:
    labels = label_failures(
        _dataset_item(),
        retrieved=_found(),
        packet=[],
        answer=_answer(abstained=True, cites=[]),
    )

    assert FailureLabel.CONTEXT_LOSS in labels


def test_abstaining_with_the_evidence_in_hand_is_premature_termination() -> None:
    labels = label_failures(
        _dataset_item(),
        retrieved=_found(),
        packet=_found(),
        answer=_answer(abstained=True, cites=[]),
    )

    assert FailureLabel.PREMATURE_TERMINATION in labels


def test_a_clean_run_gets_no_labels() -> None:
    labels = label_failures(
        _dataset_item(),
        retrieved=_found(),
        packet=_found(),
        answer=_answer(abstained=False, cites=["doc.md"]),
    )

    assert labels == ()


def test_label_summary_is_ordered_by_frequency() -> None:
    counts = summarize_labels(
        [
            (FailureLabel.MISSING_CHUNK,),
            (FailureLabel.MISSING_CHUNK, FailureLabel.CONTEXT_LOSS),
        ]
    )

    assert list(counts) == ["missing_chunk", "context_loss"]


# --- the shipped dataset --------------------------------------------------


def test_the_builtin_dataset_loads() -> None:
    dataset = load_dataset(builtin_dataset_path())

    assert dataset.name == "sample-corpus"
    assert len(dataset) >= 10
    assert any(item.unanswerable for item in dataset.items)


def test_every_shipped_span_exists_in_the_corpus_it_names() -> None:
    """Ground truth that does not appear in the source is fiction, and the
    whole laboratory would be measuring against it."""

    from pathlib import Path

    corpus_dir = Path(__file__).resolve().parents[2] / "sample_data"
    sources = {
        path.name: normalize_for_match(path.read_text(encoding="utf-8"))
        for path in corpus_dir.glob("*.md")
    }

    for item in load_dataset(builtin_dataset_path()).items:
        for expectation in item.expectations:
            text = sources.get(expectation.source_filename)
            assert text is not None, f"{item.id}: no such file {expectation.source_filename}"
            assert expectation.normalized_span in text, f"{item.id}: {expectation.must_contain!r}"


def test_an_unanswerable_item_cannot_carry_a_strong_expectation() -> None:
    from evaluation.datasets.schema import DatasetItem, Expectation

    with pytest.raises(ValueError, match="cannot be both"):
        DatasetItem(
            id="x",
            query="q",
            unanswerable=True,
            expectations=(
                Expectation(source_filename="doc.md", must_contain="something", relevance=3),
            ),
        )


def test_a_missing_dataset_is_a_configuration_error() -> None:
    from pathlib import Path

    with pytest.raises(ConfigurationError, match="not found"):
        load_dataset(Path("does-not-exist.json"))


def test_dataset_items_carry_an_ideal_gain_ordering() -> None:
    dataset = load_dataset(builtin_dataset_path())
    conflict = next(item for item in dataset.items if item.id == "latency-conflict")

    assert conflict.ideal_gains == [3, 2]
