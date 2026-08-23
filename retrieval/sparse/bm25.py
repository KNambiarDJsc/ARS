"""BM25 retrieval branch.

Reads the artifact built at ingest time (`retrieval.sparse.index`), scores
the query against it, and hydrates the winning chunk IDs from the canonical
`chunks` table.

Two behaviours the interface demands and this honours:

- **Deadline-aware.** Scoring runs in a worker thread under
  `asyncio.wait_for`, so a slow branch returns
  `RetrievalResult(succeeded=False, timed_out=True)` rather than blocking
  its siblings. BM25 is fast, so this rarely fires — but a branch that
  cannot time out is a branch whose timeout path is never tested.
- **Failure stays visible.** A missing index returns a failed result
  carrying the reason, never an empty successful one. "No documents match"
  and "the index was never built" must not look the same in a trace.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session

from core.config import Settings, get_settings
from core.schemas.enums import RetrievalMethod
from core.schemas.evidence import EvidenceCandidate
from core.schemas.retrieval import RetrievalQuery, RetrievalResult
from retrieval.interfaces.retriever import Retriever
from retrieval.sparse import index as sparse_index
from storage.database import repositories

# `rank_bm25` is imported at module scope rather than lazily: it pulls
# numpy, which costs a second or so on first import, and paying that inside
# `retrieve` would charge the BM25 branch for a library load and make the
# first query of every process look like a retrieval problem.

# Loaded artifacts, keyed by (path, mtime_ns). The mtime is part of the key
# so a rebuilt index is picked up without a restart, and a long-running API
# process never serves results from a corpus that no longer exists.
_CACHE: dict[tuple[str, int], tuple[sparse_index.BM25Artifact, BM25Okapi]] = {}


def _load_scorer(path: Path) -> tuple[sparse_index.BM25Artifact, BM25Okapi] | None:
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return None

    key = (str(path), mtime)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    artifact = sparse_index.read(path)
    if artifact is None or len(artifact) == 0:
        return None

    scorer = BM25Okapi([list(row) for row in artifact.tokens])
    _CACHE.clear()  # only ever one live generation per process
    _CACHE[key] = (artifact, scorer)
    return artifact, scorer


def clear_cache() -> None:
    """Drop loaded artifacts. Tests that rebuild an index within one mtime
    granularity need this; production relies on the mtime key."""

    _CACHE.clear()


class BM25Retriever(Retriever):
    method = RetrievalMethod.BM25

    def __init__(self, session: Session, settings: Settings | None = None) -> None:
        self._session = session
        self._settings = settings or get_settings()

    async def retrieve(self, query: RetrievalQuery, deadline_ms: float) -> RetrievalResult:
        started = time.perf_counter()
        path = sparse_index.index_path(
            self._settings.index_root, query.access.tenant_id, query.access.workspace_id
        )

        try:
            ranked = await asyncio.wait_for(
                asyncio.to_thread(self._score, path, query),
                timeout=deadline_ms / 1000.0,
            )
        except TimeoutError:
            return RetrievalResult(
                retrieval_method=self.method,
                candidates=(),
                latency_ms=(time.perf_counter() - started) * 1000,
                succeeded=False,
                timed_out=True,
                error=f"BM25 exceeded its {deadline_ms:.0f}ms budget",
            )
        except Exception as exc:
            return RetrievalResult(
                retrieval_method=self.method,
                candidates=(),
                latency_ms=(time.perf_counter() - started) * 1000,
                succeeded=False,
                error=f"BM25 failed: {exc}",
            )

        if ranked is None:
            return RetrievalResult(
                retrieval_method=self.method,
                candidates=(),
                latency_ms=(time.perf_counter() - started) * 1000,
                succeeded=False,
                error=(
                    f"no BM25 index at {path}. Run `arip ingest` — an unbuilt index "
                    f"is not an empty corpus."
                ),
            )

        chunks = repositories.get_chunks(
            self._session, [chunk_id for chunk_id, _ in ranked], query.access
        )
        candidates = tuple(
            EvidenceCandidate(
                chunk_id=chunk_id,
                document_id=chunks[chunk_id].document_id,
                content=chunks[chunk_id].content,
                score=score,
                retrieval_method=self.method,
                provenance=chunks[chunk_id].provenance,
                temporal_validity=chunks[chunk_id].temporal_validity,
            )
            for chunk_id, score in ranked
            if chunk_id in chunks
        )

        return RetrievalResult(
            retrieval_method=self.method,
            candidates=candidates,
            latency_ms=(time.perf_counter() - started) * 1000,
            succeeded=True,
        )

    def _score(self, path: Path, query: RetrievalQuery) -> list[tuple[str, float]] | None:
        loaded = _load_scorer(path)
        if loaded is None:
            return None
        artifact, scorer = loaded

        tokens = sparse_index.tokenize(query.text)
        if not tokens:
            return []

        scores = scorer.get_scores(tokens)
        ranked = sorted(
            zip(artifact.chunk_ids, scores, strict=True),
            key=lambda row: (-row[1], row[0]),
        )
        # A zero BM25 score means no query term appears in the document.
        # Returning those pads the candidate list with noise that fusion
        # then has to rank, and that reranking then has to pay for.
        return [(chunk_id, float(score)) for chunk_id, score in ranked[: query.top_k] if score > 0]
