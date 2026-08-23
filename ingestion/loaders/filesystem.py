"""Filesystem source loader.

Turns the `PATH` argument of `arip ingest` into an ordered list of files to
parse. Deliberately small: this decides *what* to ingest, never *how* —
parsing, chunking, and embedding all happen downstream.

Two behaviours worth naming:

- Unsupported files are **skipped and reported**, not silently dropped and
  not fatal. Ingesting a directory that happens to contain a `.DS_Store` or
  a `.png` should not fail the run, but "we ignored 4 files" has to reach
  the operator.
- Traversal is guarded by `core.security.path_safety`, so a symlink out of
  the requested root cannot pull an arbitrary file into the corpus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from core.exceptions import DocumentParsingError
from ingestion.parsers import supported_suffixes

# Directories that are never a corpus. Walking `.git` costs minutes and
# ingests nothing anyone wants to cite.
_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "data",
}


@dataclass(frozen=True)
class LoadResult:
    files: tuple[Path, ...]
    skipped: tuple[tuple[Path, str], ...] = field(default_factory=tuple)

    @property
    def skipped_count(self) -> int:
        return len(self.skipped)


def load_paths(root: Path, *, recursive: bool = True) -> LoadResult:
    """Collect ingestable files under `root` (or `root` itself if a file)."""

    root = root.expanduser()
    if not root.exists():
        raise DocumentParsingError(f"path does not exist: {root}")

    supported = supported_suffixes()

    if root.is_file():
        if root.suffix.lower() not in supported:
            raise DocumentParsingError(
                f"no parser handles {root.suffix or '(no extension)'} ({root})"
            )
        return LoadResult(files=(root.resolve(),))

    resolved_root = root.resolve()
    files: list[Path] = []
    skipped: list[tuple[Path, str]] = []

    candidates = sorted(root.rglob("*") if recursive else root.glob("*"))
    for candidate in candidates:
        if any(part in _SKIP_DIRS for part in candidate.parts):
            continue
        if not candidate.is_file():
            continue

        real = candidate.resolve()
        if not real.is_relative_to(resolved_root):
            skipped.append((candidate, "resolves outside the ingest root"))
            continue
        if candidate.suffix.lower() not in supported:
            skipped.append((candidate, f"no parser for {candidate.suffix or 'extensionless'}"))
            continue
        files.append(real)

    # Sorted so that two runs over the same directory ingest in the same
    # order — ordering affects chunk `order`, which affects chunk IDs.
    return LoadResult(files=tuple(sorted(files)), skipped=tuple(skipped))
