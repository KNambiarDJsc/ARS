"""`arip` CLI.

Phase 1 makes `ingest`, `index`, and `query` real. Every other command is
still registered (so the CLI surface matches `method.txt` from day one) but
raises with a clear "not implemented until Phase N" message rather than
silently doing nothing or faking a result — per the principle in
`method.txt`: "Do not create fake implementations for future features."
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
from pathlib import Path

import typer

from core.config import Settings, get_settings
from core.exceptions import ARIPError
from core.schemas.common import AccessScope
from core.telemetry import configure_logging, get_logger

app = typer.Typer(no_args_is_help=True, add_completion=False, help="ARIP CLI")


def _use_utf8_stdout() -> None:
    """Print source text as it actually is.

    Windows consoles default to a legacy code page, which turns any
    non-ASCII character in a document title or section path into `?`. A
    citation is a claim about the source, so mangling the source in the
    citation defeats the point of printing it.
    """

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            # A redirected or already-detached stream refuses; printing
            # ASCII-mangled text is better than failing to start.
            with contextlib.suppress(ValueError, OSError):
                reconfigure(encoding="utf-8", errors="replace")


_use_utf8_stdout()


def _not_implemented(command: str, phase: str) -> None:
    typer.secho(
        f"`arip {command}` is not implemented yet — lands in {phase}.",
        fg=typer.colors.YELLOW,
    )
    raise typer.Exit(code=1)


def _access(settings: Settings, tenant: str | None, workspace: str | None) -> AccessScope:
    return AccessScope(
        tenant_id=tenant or settings.default_tenant_id,
        workspace_id=workspace or settings.default_workspace_id,
    )


@app.command()
def health() -> None:
    """Check local configuration and dependencies are wired correctly."""

    configure_logging()
    logger = get_logger(__name__)
    settings = get_settings()

    typer.echo(f"env: {settings.arip_env.value}")
    typer.echo(f"database_url: {settings.database_url}")
    typer.echo(f"qdrant_url: {settings.qdrant_url}")
    typer.echo(
        f"providers: embeddings={settings.embedding_provider} "
        f"vector_store={settings.vector_store} "
        f"reranker={settings.reranker_provider} llm={settings.llm_provider}"
    )

    try:
        from storage.database.base import get_engine

        engine = get_engine(settings)
        with engine.connect():
            pass
        typer.secho("database: reachable", fg=typer.colors.GREEN)
    except Exception as exc:  # narrow at call site once real health checks exist
        logger.warning("arip.cli.health.database_unreachable", error=str(exc))
        typer.secho(f"database: unreachable ({exc})", fg=typer.colors.RED)
        sys.exit(1)

    typer.secho("ok", fg=typer.colors.GREEN)


@app.command()
def ingest(
    path: str,
    tenant: str = typer.Option(None, help="Tenant to ingest under."),
    workspace: str = typer.Option(None, help="Workspace within the tenant."),
) -> None:
    """Ingest documents from PATH (parse -> chunk -> embed -> index)."""

    configure_logging()
    settings = get_settings()
    access = _access(settings, tenant, workspace)

    from agents.baseline import build_ingestion_pipeline
    from storage.database.base import session_scope

    try:
        with session_scope() as session:
            pipeline = build_ingestion_pipeline(session, settings)
            report = asyncio.run(pipeline.ingest(Path(path), access))
    except ARIPError as exc:
        typer.secho(f"ingest failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    for skipped, reason in report.skipped_files:
        typer.secho(f"  skipped {skipped}: {reason}", fg=typer.colors.YELLOW)
    for failed, reason in report.failed:
        typer.secho(f"  FAILED  {failed}: {reason}", fg=typer.colors.RED)

    typer.echo(
        f"documents: {report.documents}  chunks: {report.chunks}  "
        f"embedded: {report.embedded}  ({report.duration_ms:.0f}ms)"
    )
    if report.index_generation_id:
        typer.echo(f"index generation: {report.index_generation_id}")

    if not report.documents:
        typer.secho("nothing ingested", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)
    # A partial success is still a failure to report: exiting 0 here would
    # let a CI pipeline treat a half-ingested corpus as a good one.
    if report.failed:
        raise typer.Exit(code=1)

    typer.secho("ok", fg=typer.colors.GREEN)


@app.command()
def index(
    path: str = typer.Argument(..., help="Path to (re)index."),
    tenant: str = typer.Option(None, help="Tenant to index under."),
    workspace: str = typer.Option(None, help="Workspace within the tenant."),
) -> None:
    """Rebuild indexes for PATH.

    Same operation as `ingest`: chunks are keyed by content hash, so
    re-running replaces rather than duplicates. Kept as its own command
    because "re-index after changing the chunker" is a different intent
    from "add new documents", and Phase 2 will give it its own flags.
    """

    ingest(path=path, tenant=tenant, workspace=workspace)


@app.command()
def query(
    text: str,
    tenant: str = typer.Option(None, help="Tenant to query as."),
    workspace: str = typer.Option(None, help="Workspace within the tenant."),
    show_trace: bool = typer.Option(True, "--trace/--no-trace", help="Print the stage trace."),
) -> None:
    """Run a query end-to-end and print the answer, citations, and trace."""

    configure_logging()
    settings = get_settings()
    access = _access(settings, tenant, workspace)

    from agents.baseline import build_query_pipeline
    from storage.database.base import session_scope

    try:
        with session_scope() as session:
            pipeline = build_query_pipeline(session, settings)
            outcome = asyncio.run(pipeline.run(text, access))
    except ARIPError as exc:
        typer.secho(f"query failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    _print_answer(outcome, show_trace=show_trace)

    if outcome.answer.abstained:
        # Abstention is a correct outcome, not an error — exit 0. The
        # caller can tell from the printed reason, and scripting against
        # "did it answer" is what `--json` will be for in Phase 2.
        return


def _print_answer(outcome, *, show_trace: bool) -> None:
    answer = outcome.answer

    typer.echo("")
    if answer.abstained:
        typer.secho("ABSTAINED", fg=typer.colors.YELLOW, bold=True)
        typer.echo(answer.abstention_reason or "no reason recorded")
    else:
        typer.secho("ANSWER", fg=typer.colors.GREEN, bold=True)
        typer.echo(answer.answer)

        typer.echo("")
        typer.secho("CITATIONS", bold=True)
        for citation in answer.citations:
            typer.echo(f"  {citation.label} {citation.source_uri}")
            typer.echo(f"       span: {citation.source_span}")
            scores = f"retrieval={citation.retrieval_score:.4f}"
            if citation.reranker_score is not None:
                scores += f"  reranker={citation.reranker_score:.4f}"
            typer.echo(f"       {scores}  version={citation.document_version}")

    typer.echo("")
    typer.secho("RETRIEVAL", bold=True)
    for summary in answer.retrieval_summary:
        status = "ok" if summary.succeeded else ("timeout" if summary.timed_out else "failed")
        line = (
            f"  {summary.retrieval_method.value:<8} {status:<8} "
            f"{summary.candidate_count:>3} candidates  {summary.latency_ms:.0f}ms"
        )
        if summary.top_score is not None:
            line += f"  top={summary.top_score:.4f}"
        typer.echo(line)
        if summary.error:
            typer.secho(f"           {summary.error}", fg=typer.colors.YELLOW)

    typer.echo("")
    typer.secho("LATENCY", bold=True)
    for component, value in answer.latency.as_dict().items():
        typer.echo(f"  {component:<26} {value:>8.1f}ms")
    typer.echo(f"  {'total':<26} {answer.latency.total_ms:>8.1f}ms")

    typer.echo("")
    typer.echo(f"confidence: {answer.confidence:.3f}   evidence: {answer.evidence_item_count}")
    typer.echo(f"trace_id:   {answer.trace_id}")

    if show_trace:
        typer.echo("")
        typer.secho("TRACE", bold=True)
        typer.echo("  " + outcome.trace.render())


# --- evaluation helpers ---------------------------------------------------


def _single_config_suite():
    """The current settings, expressed as a one-experiment suite.

    `arip evaluate` scores what is configured right now; `arip experiment
    run` compares alternatives. Building the config from settings rather
    than hard-coding it means the two commands measure the same thing when
    they are pointed at the same setup.
    """

    from evaluation.experiments import ExperimentConfig, ExperimentSuite

    settings = get_settings()
    reranker = settings.reranker_provider.strip().lower()
    config = ExperimentConfig(
        name="current-settings",
        embedding=settings.embedding_provider,
        reranker=None if reranker in ("none", "", "off", "disabled") else reranker,
        description="The configuration this environment is currently set to.",
    )
    return ExperimentSuite(name="evaluate", experiments=(config,))


def _resolve_dataset(name: str):
    from evaluation.datasets import builtin_dataset_path, load_dataset

    candidate = Path(name)
    return load_dataset(candidate if candidate.exists() else builtin_dataset_path(name))


def _run_suite(*, suite, dataset_name, tenant, workspace, report_path) -> None:
    configure_logging()
    settings = get_settings()
    access = _access(settings, tenant, workspace)

    from evaluation.experiments import ExperimentRunner, store
    from evaluation.experiments.reports import render
    from storage.database.base import session_scope

    try:
        dataset = _resolve_dataset(dataset_name)
    except ARIPError as exc:
        typer.secho(f"{exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"dataset {dataset.name} v{dataset.version} ({len(dataset)} items), "
        f"{len(suite.experiments)} configuration(s)"
    )

    results = []
    skipped: list[tuple[str, str]] = []

    with session_scope() as session:
        runner = ExperimentRunner(session, access, settings)
        for config in suite.experiments:
            typer.echo(f"  running {config.name} ({config.id}) ...")
            try:
                result = asyncio.run(runner.run(config, dataset))
            except ARIPError as exc:
                # One unbuildable configuration must not discard the
                # results of the ones that ran. A missing optional
                # dependency is the common case, and losing three good
                # comparisons to it would be absurd.
                typer.secho(f"    skipped: {exc}", fg=typer.colors.YELLOW)
                skipped.append((config.name, str(exc)))
                continue
            store.save(session, result)
            results.append(result)

    if not results:
        typer.secho("every configuration failed; nothing to report.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    rendered = render(results, suite_name=suite.name, skipped=skipped)
    typer.echo("")
    typer.echo(rendered)

    if report_path:
        Path(report_path).write_text(rendered, encoding="utf-8")
        typer.secho(f"report written to {report_path}", fg=typer.colors.GREEN)


def _render_stored(rows, names, comparison_table, failure_table) -> str:
    """Render stored rows without re-running anything.

    Deliberately a separate path from `render`: this reads history, and
    history includes runs made under component versions that no longer
    exist, so the versions column comes from the stored row rather than
    from what is installed now.
    """

    lines = ["# Stored experiment comparison", ""]
    header = ["experiment", "dataset", "recall@10", "ndcg@10", "p95 ms", "run at"]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    for row in rows:
        experiment = names.get(row.experiment_id)
        metrics = row.metrics or {}
        lines.append(
            "| {name} | {dataset} v{version} | {recall:.3f} | {ndcg:.3f} | {p95:.0f} | {at} |".format(
                name=experiment.name if experiment else row.experiment_id,
                dataset=row.dataset_name,
                version=row.dataset_version,
                recall=metrics.get("recall@10", 0.0),
                ndcg=metrics.get("ndcg@10", 0.0),
                p95=(row.latency_ms or {}).get("total_p95_ms", 0.0),
                at=row.created_at.isoformat(timespec="seconds"),
            )
        )

    failures = {
        label: sum((row.failure_counts or {}).get(label, 0) for row in rows)
        for row in rows
        for label in (row.failure_counts or {})
    }
    if failures:
        lines += ["", "## Failure labels across all stored runs", ""]
        lines += ["| label | count |", "|---|---|"]
        for label, count in sorted(failures.items(), key=lambda item: (-item[1], item[0])):
            lines.append(f"| {label} | {count} |")

    return "\n".join(lines) + "\n"


@app.command()
def evaluate(
    dataset: str = typer.Argument(
        "sample-corpus", help="Dataset name (built-in) or path to a dataset JSON file."
    ),
    tenant: str = typer.Option(None, help="Tenant whose corpus to evaluate against."),
    workspace: str = typer.Option(None, help="Workspace within the tenant."),
    report: str = typer.Option(None, help="Write the Markdown report to this path."),
) -> None:
    """Score the current configuration against a benchmark dataset.

    One configuration, taken from settings. Use `arip experiment run` to
    compare several.
    """

    _run_suite(
        suite=_single_config_suite(),
        dataset_name=dataset,
        tenant=tenant,
        workspace=workspace,
        report_path=report,
    )


experiment_app = typer.Typer(no_args_is_help=True, help="Retrieval laboratory experiments")
app.add_typer(experiment_app, name="experiment")


@experiment_app.command("run")
def experiment_run(
    config_path: str = typer.Argument(
        None, help="Experiment config JSON. Omit to run the built-in B1-B4 baselines."
    ),
    dataset: str = typer.Option("sample-corpus", help="Dataset name or path."),
    tenant: str = typer.Option(None, help="Tenant whose corpus to evaluate against."),
    workspace: str = typer.Option(None, help="Workspace within the tenant."),
    report: str = typer.Option(None, help="Write the Markdown report to this path."),
) -> None:
    """Run one or more configurations and report the comparison."""

    from evaluation.experiments import baseline_suite, load_suite

    suite = load_suite(Path(config_path)) if config_path else baseline_suite()
    _run_suite(
        suite=suite,
        dataset_name=dataset,
        tenant=tenant,
        workspace=workspace,
        report_path=report,
    )


@experiment_app.command("compare")
def experiment_compare(
    report: str = typer.Option(None, help="Write the Markdown report to this path."),
) -> None:
    """Compare the latest stored result for every experiment run so far."""

    from evaluation.experiments import store
    from evaluation.experiments.reports import comparison_table, failure_table
    from storage.database.base import session_scope

    with session_scope() as session:
        rows = store.latest_results(session)
        if not rows:
            typer.secho(
                "no stored results yet - run `arip experiment run` first.",
                fg=typer.colors.YELLOW,
            )
            raise typer.Exit(code=1)
        names = store.experiments_by_id(session, [row.experiment_id for row in rows])
        rendered = _render_stored(rows, names, comparison_table, failure_table)

    typer.echo(rendered)
    if report:
        Path(report).write_text(rendered, encoding="utf-8")
        typer.secho(f"report written to {report}", fg=typer.colors.GREEN)


@experiment_app.command("registries")
def experiment_registries() -> None:
    """List every registered component name."""

    from evaluation.registries import describe

    for kind, names in describe().items():
        typer.secho(f"{kind}:", bold=True)
        for name in names:
            typer.echo(f"  {name}")


@app.command()
def trace(trace_id: str) -> None:
    """Print the full trace for a given trace_id."""

    _not_implemented("trace", "Phase 4")


wiki_app = typer.Typer(no_args_is_help=True, help="Knowledge workspace")
app.add_typer(wiki_app, name="wiki")


@wiki_app.command("build")
def wiki_build() -> None:
    _not_implemented("wiki build", "Phase 3")


if __name__ == "__main__":
    app()
