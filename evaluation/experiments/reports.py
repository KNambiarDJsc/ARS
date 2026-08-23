"""Experiment reports: comparison tables, failure reports, Pareto frontiers.

Rendered as Markdown so a report can be committed next to the code that
produced it and reviewed in a diff. A report nobody can read six months
later is not a research artifact.

Every table carries the dataset name and version, and every row carries the
resolved component versions. `method.txt` asks for reproducible experiment
reports, and a number without the versions that produced it is not
reproducible — it is just a number.
"""

from __future__ import annotations

from collections.abc import Sequence

from evaluation.experiments import pareto
from evaluation.experiments.runner import ExperimentResult

# The headline columns. Every metric is kept in the result; a table showing
# all of them is unreadable, and unreadable reports do not get read.
HEADLINE_METRICS = (
    "recall@10",
    "ndcg@10",
    "mrr",
    "context_precision",
    "citation_accuracy",
    "citation_completeness",
    "abstention_correct",
)


#: Component versions that mark a run as *not* production-representative.
#: Benchmarking these measures the stand-in, not the architecture.
_OFFLINE_MARKERS = ("hashing/", "extractive")


def _offline_components(results: Sequence[ExperimentResult]) -> list[str]:
    found = {
        version
        for result in results
        for version in result.component_versions.values()
        if any(version.startswith(marker) for marker in _OFFLINE_MARKERS)
    }
    return sorted(found)


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def comparison_table(results: Sequence[ExperimentResult]) -> str:
    if not results:
        return "_No experiments run._"

    header = ["experiment", *HEADLINE_METRICS, "p95 ms"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    for result in sorted(results, key=lambda r: -r.metrics.get("ndcg@10", 0.0)):
        row = [result.config.name]
        row += [_fmt(result.metrics.get(metric, 0.0)) for metric in HEADLINE_METRICS]
        row.append(f"{result.latency.get('total_p95_ms', 0.0):.0f}")
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def failure_table(results: Sequence[ExperimentResult]) -> str:
    """Failure labels per experiment.

    The most actionable table in the report: a single quality number says a
    configuration is worse, and this says which stage made it worse.
    """

    labels = sorted({label for result in results for label in result.failure_counts})
    if not labels:
        return "_No failures labelled._"

    header = ["experiment", *labels]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for result in results:
        row = [result.config.name]
        row += [str(result.failure_counts.get(label, 0)) for label in labels]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def pareto_section(results: Sequence[ExperimentResult], quality_metric: str = "ndcg@10") -> str:
    points = [pareto.to_point(result, quality_metric) for result in results]
    on_frontier = pareto.frontier(points)

    lines = [
        f"Quality axis: `{quality_metric}` (maximize). "
        "Latency axis: total p95 ms (minimize). Cost axis: USD/query (minimize).",
        "",
        "**On the frontier** -- no other configuration is at least as good "
        "everywhere and better somewhere:",
        "",
        "| experiment | quality | p95 ms | cost |",
        "|---|---|---|---|",
    ]
    for point in on_frontier:
        lines.append(
            f"| {point.label} | {_fmt(point.quality)} | {point.latency_ms:.0f} | "
            f"{point.cost_usd:.4f} |"
        )

    losers = pareto.dominated(points)
    if losers:
        lines += ["", "**Dominated** -- strictly worse than something else:", ""]
        lines += ["| experiment | quality | p95 ms | dominated by |", "|---|---|---|---|"]
        for point in losers:
            by = ", ".join(pareto.dominators(point, points))
            lines.append(
                f"| {point.label} | {_fmt(point.quality)} | {point.latency_ms:.0f} | {by} |"
            )
    else:
        lines += [
            "",
            "_Nothing is dominated: every configuration wins on some axis. "
            "Choosing between them is an answer-contract decision, not a "
            "benchmark one._",
        ]

    return "\n".join(lines)


def worst_items(result: ExperimentResult, limit: int = 5) -> str:
    """The queries this configuration handled worst.

    Aggregates hide the shape of a failure. Two configurations with the
    same mean recall can fail on completely different queries, and only
    this table shows that.
    """

    failing = [item for item in result.items if item.failed]
    if not failing:
        return "_No labelled failures._"

    ranked = sorted(failing, key=lambda item: item.metrics.get("recall@10", 0.0))[:limit]
    lines = ["| item | recall@10 | labels | query |", "|---|---|---|---|"]
    for item in ranked:
        labels = ", ".join(label.value for label in item.failure_labels)
        lines.append(
            f"| `{item.item_id}` | {_fmt(item.metrics.get('recall@10', 0.0))} | "
            f"{labels} | {item.query} |"
        )
    return "\n".join(lines)


def render(
    results: Sequence[ExperimentResult],
    *,
    suite_name: str = "experiment",
    skipped: Sequence[tuple[str, str]] = (),
) -> str:
    """Render the full report.

    Configurations in `skipped` are named with their reason rather than
    omitted. A comparison table quietly containing three rows where four
    were requested invites the reader to conclude the fourth lost.
    """

    if not results:
        return f"# {suite_name}\n\n_No experiments ran._\n"

    first = results[0]
    unsatisfiable = sum(result.unsatisfiable_expectations for result in results)

    sections = [
        f"# Experiment report: {suite_name}",
        "",
        f"- Dataset: `{first.dataset_name}` v{first.dataset_version} "
        f"({len(first.items)} items, {first.answerable_items} answerable)",
        f"- Run: {first.started_at.isoformat()}",
        f"- Configurations: {len(results)}",
        "",
    ]

    if unsatisfiable:
        sections += [
            f"> **Warning:** {unsatisfiable} ground-truth expectation(s) could not be "
            f"satisfied by any chunk in the corpus. A chunker that splits a span "
            f"mid-sentence makes a correct retrieval unscoreable -- these items are "
            f"scoring zero for a reason that is not retrieval's fault. See "
            f"`docs/decisions/007-benchmark-ground-truth.md`.",
            "",
        ]

    offline = _offline_components(results)
    if offline:
        sections += [
            "> **These numbers do not describe production quality.** The run used "
            + ", ".join(f"`{name}`" for name in offline)
            + " -- offline stand-ins with genuinely worse retrieval quality "
            "(`docs/decisions/006-phase-1-stack.md`, decision 5). Comparisons "
            "*between rows* are valid, because every row used the same "
            "components. Any absolute reading, and in particular any conclusion "
            "about dense retrieval, is measuring the stand-in.",
            "",
        ]

    if skipped:
        sections += [
            "> **Not run:** "
            + "; ".join(f"`{name}` ({reason})" for name, reason in skipped)
            + ". These configurations are absent from every table below, "
            "which is not the same as having lost.",
            "",
        ]

    sections += [
        "## Comparison",
        "",
        comparison_table(results),
        "",
        "Retrieval and citation columns are averaged over answerable items "
        "only; `abstention_correct` is averaged over all of them. "
        "`context_precision` has a ceiling of "
        "`expectations / packet size`, so it is comparable between rows and "
        "meaningless as an absolute grade -- see "
        "`evaluation/metrics/answers.py`.",
        "",
        "## Pareto frontier",
        "",
        pareto_section(results),
        "",
        "## Failures by label",
        "",
        failure_table(results),
        "",
        "## Component versions",
        "",
        "| experiment | " + " | ".join(sorted(first.component_versions)) + " |",
        "|" + "---|" * (len(first.component_versions) + 1),
    ]
    for result in results:
        row = [result.config.name]
        row += [result.component_versions.get(key, "") for key in sorted(first.component_versions)]
        sections.append("| " + " | ".join(row) + " |")

    sections += ["", "## Worst queries per configuration", ""]
    for result in results:
        sections += [f"### {result.config.name}", "", worst_items(result), ""]

    return "\n".join(sections) + "\n"
