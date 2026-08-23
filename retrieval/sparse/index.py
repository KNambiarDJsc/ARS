"""Persisted BM25 index artifact.

`docs/retrieval-engineering.md` (performance rules): *no index rebuild on
the query path*. BM25 is cheap enough that rebuilding per query would work
and would be wrong — it makes latency scale with corpus size on every
request, and it hides the cost until the corpus is large enough for it to
matter.

So the tokenized corpus is built once at ingest and written to disk. The
query path loads it, caches it in-process keyed by path and mtime, and
never tokenizes a document again.

The artifact stores token lists and chunk IDs, not chunk *content*. Content
lives in the `chunks` table, which stays the single source of truth; the
index is a rebuildable projection of it, and is treated as disposable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.schemas.document import Chunk

# Bump when tokenization changes: an artifact tokenized under one scheme
# and queried under another silently retrieves nothing.
INDEX_FORMAT_VERSION = 2

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-_][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, keeping internal `.`, `-`, `_`.

    Those separators are kept because the terms that most need exact
    matching in a technical corpus contain them: `p95`, `voyage-4-large`,
    `read-path`, `0.87`. Splitting on them turns a precise query into a
    vague one, which is the specific failure BM25 is here to prevent.
    """

    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class BM25Artifact:
    chunk_ids: tuple[str, ...]
    tokens: tuple[tuple[str, ...], ...]
    built_at: datetime
    tenant_id: str
    workspace_id: str | None
    format_version: int = INDEX_FORMAT_VERSION

    def __len__(self) -> int:
        return len(self.chunk_ids)


def index_path(index_root: Path, tenant_id: str, workspace_id: str | None) -> Path:
    """One artifact per tenant/workspace.

    Separate files rather than one file with a tenant column: a tenant's
    index should be deletable, and its scores should not be affected by
    another tenant's document frequencies. BM25 IDF is corpus-wide, so a
    shared index would leak the *shape* of one tenant's corpus into
    another's ranking.
    """

    scope = workspace_id or "_default"
    return index_root / "bm25" / f"{tenant_id}__{scope}.json"


def build(chunks: list[Chunk], tenant_id: str, workspace_id: str | None) -> BM25Artifact:
    return BM25Artifact(
        chunk_ids=tuple(chunk.id for chunk in chunks),
        tokens=tuple(tuple(tokenize(chunk.content)) for chunk in chunks),
        built_at=datetime.now(UTC),
        tenant_id=tenant_id,
        workspace_id=workspace_id,
    )


def write(artifact: BM25Artifact, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": artifact.format_version,
        "built_at": artifact.built_at.isoformat(),
        "tenant_id": artifact.tenant_id,
        "workspace_id": artifact.workspace_id,
        "chunk_ids": list(artifact.chunk_ids),
        "tokens": [list(row) for row in artifact.tokens],
    }
    # Write-then-rename, so a crash mid-write cannot leave a half-written
    # index that loads as a silently truncated corpus.
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(path)


def read(path: Path) -> BM25Artifact | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format_version") != INDEX_FORMAT_VERSION:
        # Refuse rather than guess. A stale artifact is a rebuild, and the
        # caller reports it as "not indexed" so the operator re-runs ingest.
        return None
    return BM25Artifact(
        chunk_ids=tuple(payload["chunk_ids"]),
        tokens=tuple(tuple(row) for row in payload["tokens"]),
        built_at=datetime.fromisoformat(payload["built_at"]),
        tenant_id=payload["tenant_id"],
        workspace_id=payload["workspace_id"],
        format_version=payload["format_version"],
    )
