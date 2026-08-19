"""`arip` CLI.

`arip health` is the only fully-working command in Phase 0. Every other
command is registered now (so the CLI surface matches method.txt from day
one) but raises `typer.Exit` with a clear "not implemented until Phase N"
message rather than silently doing nothing or faking a result — see
PRINCIPLE in method.txt: "Do not create fake implementations for future
features."
"""

from __future__ import annotations

import sys

import typer

from core.config import get_settings
from core.telemetry import configure_logging, get_logger

app = typer.Typer(no_args_is_help=True, add_completion=False, help="ARIP CLI")


def _not_implemented(command: str, phase: str) -> None:
    typer.secho(
        f"`arip {command}` is not implemented yet — lands in {phase}.",
        fg=typer.colors.YELLOW,
    )
    raise typer.Exit(code=1)


@app.command()
def health() -> None:
    """Check local configuration and dependencies are wired correctly."""

    configure_logging()
    logger = get_logger(__name__)
    settings = get_settings()

    typer.echo(f"env: {settings.arip_env.value}")
    typer.echo(f"database_url: {settings.database_url}")
    typer.echo(f"qdrant_url: {settings.qdrant_url}")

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
def ingest(path: str) -> None:
    """Ingest documents from PATH (Docling parse -> chunk -> embed -> index)."""

    _not_implemented("ingest", "Phase 1")


@app.command()
def index(document_id: str) -> None:
    """(Re)index a single document."""

    _not_implemented("index", "Phase 1")


@app.command()
def query(text: str) -> None:
    """Run a query end-to-end and print the answer, citations, and trace."""

    _not_implemented("query", "Phase 1")


@app.command()
def evaluate(dataset: str) -> None:
    """Run the evaluation suite against a benchmark dataset."""

    _not_implemented("evaluate", "Phase 2")


experiment_app = typer.Typer(no_args_is_help=True, help="Retrieval laboratory experiments")
app.add_typer(experiment_app, name="experiment")


@experiment_app.command("run")
def experiment_run(config_path: str) -> None:
    _not_implemented("experiment run", "Phase 2")


@experiment_app.command("compare")
def experiment_compare() -> None:
    _not_implemented("experiment compare", "Phase 2")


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
