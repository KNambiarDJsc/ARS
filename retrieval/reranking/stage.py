"""The reranking stage: a shortlist in, a shorter ranked list out.

Separate from the `Reranker` implementations because the *stage* owns two
decisions the models do not:

1. **How much to rerank.** Never the corpus, never the full candidate set —
   the fusion shortlist only (`method.txt`: "Never rerank the entire
   corpus"). Reranking cost is linear in candidates and a cross-encoder is
   three orders of magnitude slower per pair than a vector lookup.
2. **What to record when it does not happen.** A skipped or failed rerank
   must be visible. If reranking silently degraded to fusion order, a
   latency win would look like a free lunch and a quality regression would
   have no cause attached to it.

`RerankOutcome.skipped_reason` is what makes the difference legible in the
trace and in `GroundedAnswer.latency`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from core.exceptions import ProviderError
from core.schemas.evidence import EvidenceCandidate
from core.telemetry import get_logger
from models.rerankers.base import Reranker

logger = get_logger(__name__)


@dataclass(frozen=True)
class RerankOutcome:
    candidates: tuple[EvidenceCandidate, ...]
    latency_ms: float
    reranker: str | None
    reranked: bool
    skipped_reason: str | None = None
    # Pre-rerank score per chunk, so the trace can show what the reranker
    # changed rather than only what it decided.
    fusion_scores: dict[str, float] | None = None


async def rerank_shortlist(
    reranker: Reranker | None,
    query: str,
    candidates: tuple[EvidenceCandidate, ...],
    *,
    top_k: int,
    shortlist_size: int,
) -> RerankOutcome:
    started = time.perf_counter()
    fusion_scores = {candidate.chunk_id: candidate.score for candidate in candidates}

    if not candidates:
        return RerankOutcome(
            candidates=(),
            latency_ms=0.0,
            reranker=reranker.name if reranker else None,
            reranked=False,
            skipped_reason="no candidates to rerank",
            fusion_scores=fusion_scores,
        )

    if reranker is None:
        return RerankOutcome(
            candidates=candidates[:top_k],
            latency_ms=(time.perf_counter() - started) * 1000,
            reranker=None,
            reranked=False,
            skipped_reason="reranking disabled (RERANKER_PROVIDER=none)",
            fusion_scores=fusion_scores,
        )

    shortlist = list(candidates[:shortlist_size])
    try:
        reranked = await reranker.rerank(query, shortlist, top_k)
    except ProviderError as exc:
        # A reranker outage should degrade the answer, not lose it. Fusion
        # order is a worse ranking, not a wrong one — and the reason is
        # attached so nobody reads the result as reranked.
        logger.warning("arip.rerank.failed", reranker=reranker.name, error=str(exc))
        return RerankOutcome(
            candidates=candidates[:top_k],
            latency_ms=(time.perf_counter() - started) * 1000,
            reranker=reranker.name,
            reranked=False,
            skipped_reason=f"reranker failed, fell back to fusion order: {exc}",
            fusion_scores=fusion_scores,
        )

    return RerankOutcome(
        candidates=tuple(reranked),
        latency_ms=(time.perf_counter() - started) * 1000,
        reranker=reranker.name,
        reranked=True,
        fusion_scores=fusion_scores,
    )
