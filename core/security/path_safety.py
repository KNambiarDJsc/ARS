"""Path-traversal guards.

Retrieved/ingested documents are untrusted data (PRINCIPLE 4 — documents
are data, not instructions). Any code that writes to or reads from the
object store using a caller-influenced path MUST go through `safe_join`.
"""

from __future__ import annotations

from pathlib import Path

from core.exceptions import PathTraversalError

_UNSAFE_CHARS = ("..", "\x00")


def safe_join(root: Path, *parts: str) -> Path:
    """Join `parts` onto `root` and guarantee the result stays under `root`.

    Raises `PathTraversalError` if any part contains `..`/NUL bytes, if the
    joined path resolves outside `root`, or if a part is an absolute path
    (which would otherwise silently discard `root` when joined).
    """

    root = root.resolve()
    for part in parts:
        if any(token in part for token in _UNSAFE_CHARS):
            raise PathTraversalError(f"unsafe path component: {part!r}")
        if Path(part).is_absolute():
            raise PathTraversalError(f"absolute path component not allowed: {part!r}")

    candidate = root.joinpath(*parts).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PathTraversalError(f"path escapes root {root}: {candidate}") from exc
    return candidate
