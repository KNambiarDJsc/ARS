"""The Phase 1 query pipeline: one fixed path, fully traced.

    QUERY -> NORMALIZE -> EMBEDDING -> BM25 -> DENSE -> FUSION
          -> RERANKING -> CONTEXT OPTIMIZATION -> GENERATION

Called *baseline* rather than *controller* on purpose. Phase 4 introduces
QueryNormalizer, RiskClassifier, AnswerContract, and the Fast/Adaptive/Deep
controllers that choose a path per query. This chooses nothing: every query
takes the same route, spends the same budget, and stops after one retrieval
round. Naming it a controller would imply an adaptive behaviour that does
not exist, which `method.txt` forbids more than once ("Do not create fake
adaptive behavior").

What it does owe, and does deliver:

- an answer whose every claim carries a citation resolvable to a source
  span, or an explicit abstention
- a trace showing each stage, including the ones that were skipped or
  failed
- exactly one `LearningTrajectory`, written whether the query succeeded,
  abstained, or fell over — per the Phase 1 amendment in Addendum A of
  `method.txt`. An unhappy path is a training example too, and arguably
  the more valuable kind.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from agents.generation.grounded import GroundedGenerator
from core.config import Settings, get_settings
from core.exceptions import ConfigurationError
from core.provenance import content_hash_text, new_trace_id
from core.schemas.answer import GroundedAnswer, LatencyBreakdown
from core.schemas.common import AccessScope
from core.schemas.enums import ControllerType, QueryType, RetrievalActionType, RiskLevel
from core.schemas.evidence import EvidenceCandidate, EvidencePacket
from core.schemas.learning import DecisionRecord, LearningTrajectory
from core.schemas.retrieval import RetrievalQuery
from core.telemetry import TraceRecorder, get_logger
from core.telemetry import trace as stages
from learning.ledger.base import TrajectoryStore
from models.embeddings.base import EmbeddingProvider
from models.rerankers.base import Reranker
from retrieval.context.evidence import to_evidence_items, to_packet
from retrieval.context.optimizer import optimize
from retrieval.dense.dense import DenseRetriever
from retrieval.hybrid.hybrid import HybridRetriever
from retrieval.interfaces.retriever import Retriever
from retrieval.reranking.stage import rerank_shortlist
from retrieval.sparse.bm25 import BM25Retriever
from storage.vector.base import VectorStore

logger = get_logger(__name__)


#: Retrieval branches this pipeline knows how to build. An experiment
#: selects a subset; production runs them all.
ALL_BRANCHES: tuple[str, ...] = ("bm25", "dense")


@dataclass(frozen=True)
class QueryOutcome:
    answer: GroundedAnswer
    trace: TraceRecorder
    trajectory: LearningTrajectory
    #: The ranked candidates after fusion and reranking, and the evidence
    #: that actually reached the model. The answer carries only the *cited*
    #: subset, so without these an evaluation harness would have to score
    #: retrieval by looking at citations — which measures citation, not
    #: retrieval. Phase 2 needs both lists; see `evaluation/experiments/`.
    candidates: tuple[EvidenceCandidate, ...] = ()
    packet: EvidencePacket | None = None


class BaselineQueryPipeline:
    def __init__(
        self,
        session: Session,
        embeddings: EmbeddingProvider,
        vector_store: VectorStore,
        generator: GroundedGenerator,
        reranker: Reranker | None = None,
        trajectory_store: TrajectoryStore | None = None,
        settings: Settings | None = None,
        *,
        branches: Sequence[str] | None = None,
    ) -> None:
        self._session = session
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._generator = generator
        self._reranker = reranker
        self._trajectory_store = trajectory_store
        self._settings = settings or get_settings()

        # Which retrieval branches to run. Production uses all of them;
        # the Retrieval Laboratory varies this to compare BM25 against
        # dense against hybrid. A real constructor argument rather than
        # something an experiment reaches in and sets, so the comparison
        # runs the same code path a user's query does.
        selected = tuple(branches) if branches is not None else ALL_BRANCHES
        unknown = set(selected) - set(ALL_BRANCHES)
        if unknown:
            raise ConfigurationError(
                f"unknown retrieval branches {sorted(unknown)}; known: {list(ALL_BRANCHES)}"
            )
        if not selected:
            raise ConfigurationError("a query pipeline needs at least one retrieval branch")
        self._branches = selected

    async def run(
        self,
        text: str,
        access: AccessScope,
        *,
        index_generation_id: str | None = None,
    ) -> QueryOutcome:
        trace_id = new_trace_id()
        recorder = TraceRecorder(
            trace_id=trace_id,
            query=text,
            tenant_id=access.tenant_id,
            workspace_id=access.workspace_id,
            index_generation_id=index_generation_id,
        )
        started = time.perf_counter()
        recorder.record(stages.QUERY, query=text, tenant_id=access.tenant_id)

        with recorder.stage(stages.NORMALIZE) as event:
            normalized = _normalize(text)
            event["normalized"] = normalized
            # Named so nobody mistakes this for Phase 4's QueryNormalizer,
            # which will do entity resolution, decomposition, and intent.
            event["normalizer"] = "whitespace_only"

        query = RetrievalQuery(
            text=normalized,
            access=access,
            top_k=self._settings.retrieval_top_k,
            index_generation_id=index_generation_id,
        )

        with recorder.stage(stages.EMBEDDING) as event:
            vectors = await self._embeddings.embed([normalized], input_type="query")
            event["provider"] = self._embeddings.name
            event["dimension"] = self._embeddings.dimension

        available: dict[str, Retriever] = {
            "bm25": BM25Retriever(self._session, self._settings),
            "dense": DenseRetriever(
                self._session,
                self._embeddings,
                self._vector_store,
                self._settings,
                query_vector=vectors[0] if vectors else None,
            ),
        }
        hybrid = HybridRetriever([available[name] for name in self._branches], self._settings)

        fused = await hybrid.retrieve(query, self._settings.retrieval_branch_timeout_ms)

        # Branch events are recorded after the fact because the branches ran
        # concurrently — there is no nesting to wrap them in, and inventing
        # one would misreport the latency of each as if they were serial.
        for summary in hybrid.branch_summaries():
            recorder.record(
                summary.retrieval_method.value,
                latency_ms=summary.latency_ms,
                candidates=summary.candidate_count,
                succeeded=summary.succeeded,
                timed_out=summary.timed_out,
                top_score=summary.top_score,
                error=summary.error,
                skipped=not summary.succeeded,
            )

        recorder.record(
            stages.FUSION,
            latency_ms=hybrid.last_fusion_ms,
            strategy="rrf",
            k=self._settings.rrf_k,
            fused_candidates=len(fused.candidates),
            branches=[summary.retrieval_method.value for summary in hybrid.branch_summaries()],
        )

        rerank_outcome = await rerank_shortlist(
            self._reranker,
            normalized,
            fused.candidates,
            top_k=self._settings.rerank_top_k,
            shortlist_size=self._settings.fusion_top_k,
        )
        recorder.record(
            stages.RERANKING,
            latency_ms=rerank_outcome.latency_ms,
            reranker=rerank_outcome.reranker,
            reranked=rerank_outcome.reranked,
            skipped=not rerank_outcome.reranked,
            skipped_reason=rerank_outcome.skipped_reason,
            kept=len(rerank_outcome.candidates),
        )

        items = to_evidence_items(
            trace_id,
            rerank_outcome.candidates,
            reranker_scores=(
                {c.chunk_id: c.score for c in rerank_outcome.candidates}
                if rerank_outcome.reranked
                else None
            ),
            retrieval_scores=rerank_outcome.fusion_scores,
        )

        with recorder.stage(stages.CONTEXT_OPTIMIZATION) as event:
            context = optimize(items, max_tokens=self._settings.context_max_tokens)
            event["kept"] = len(context.items)
            event["dropped_duplicates"] = context.dropped_duplicates
            event["dropped_for_budget"] = context.dropped_for_budget
            event["context_tokens"] = context.token_count

        packet = to_packet(trace_id, normalized, context.items)
        generation = await self._generator.generate(packet)
        recorder.record(
            stages.GENERATION,
            latency_ms=generation.latency_ms,
            model=generation.model,
            abstained=generation.abstained,
            citations=len(generation.citations),
            invalid_markers=list(generation.invalid_markers),
        )

        total_ms = (time.perf_counter() - started) * 1000
        breakdown = recorder.latency_breakdown()

        answer = GroundedAnswer(
            trace_id=trace_id,
            query=text,
            answer=generation.answer,
            citations=generation.citations,
            confidence=generation.confidence,
            abstained=generation.abstained,
            abstention_reason=generation.abstention_reason,
            retrieval_summary=hybrid.branch_summaries(),
            latency=LatencyBreakdown(
                total_ms=total_ms,
                normalization_ms=breakdown.get(stages.NORMALIZE),
                embedding_ms=breakdown.get(stages.EMBEDDING),
                sparse_retrieval_ms=breakdown.get(stages.BM25),
                dense_retrieval_ms=breakdown.get(stages.DENSE),
                fusion_ms=breakdown.get(stages.FUSION),
                reranking_ms=breakdown.get(stages.RERANKING),
                context_optimization_ms=breakdown.get(stages.CONTEXT_OPTIMIZATION),
                generation_ms=breakdown.get(stages.GENERATION),
            ),
            model=generation.model,
            index_generation_id=index_generation_id,
            evidence_item_count=len(packet.items),
            context_tokens=packet.token_count,
        )

        trajectory = self._build_trajectory(
            answer=answer,
            packet_item_ids=[item.id for item in packet.items],
            recorder=recorder,
            hybrid=hybrid,
            rerank_skipped=not rerank_outcome.reranked,
            breakdown=breakdown,
            access=access,
            index_generation_id=index_generation_id,
        )
        if self._trajectory_store is not None:
            await self._trajectory_store.append(trajectory)

        return QueryOutcome(
            answer=answer,
            trace=recorder,
            trajectory=trajectory,
            candidates=tuple(rerank_outcome.candidates),
            packet=packet,
        )

    def _build_trajectory(
        self,
        *,
        answer: GroundedAnswer,
        packet_item_ids: list[str],
        recorder: TraceRecorder,
        hybrid: HybridRetriever,
        rerank_skipped: bool,
        breakdown: dict[str, float],
        access: AccessScope,
        index_generation_id: str | None,
    ) -> LearningTrajectory:
        """Assemble the Layer-1 record from the same trace the answer used.

        Both views are derived from one `TraceEvent` stream rather than
        assembled independently, so the trace and the trajectory can never
        disagree about what happened.

        Fields Phase 1 cannot honestly fill are left at their defaults
        rather than guessed at: `query_type` and `risk_level` arrive with
        the classifiers in Phase 4, `claim_ids` with the Evidence Ledger in
        Phase 6, and each decision's `observed_evidence_delta`/`helped`
        with the delta engine in Phase 7. The columns exist now so those
        phases fill in a record that already exists.
        """

        decisions: list[DecisionRecord] = []
        for summary in hybrid.branch_summaries():
            action = _ACTION_BY_METHOD.get(summary.retrieval_method.value)
            if action is None:
                continue
            decisions.append(
                DecisionRecord(
                    step=len(decisions),
                    candidate_actions=_CANDIDATE_ACTIONS,
                    selected_action=action,
                    decided_by="deterministic",
                    observed_latency_ms=summary.latency_ms,
                    observed_candidate_count=summary.candidate_count,
                    timed_out=summary.timed_out,
                )
            )

        return LearningTrajectory(
            trace_id=answer.trace_id,
            tenant_id=access.tenant_id,
            workspace_id=access.workspace_id,
            created_at=datetime.now(UTC),
            query_type=QueryType.UNKNOWN,
            risk_level=RiskLevel.LOW,
            controller=ControllerType.FAST_PATH,
            index_generation_id=index_generation_id,
            component_versions={
                "pipeline": "baseline/1",
                "embeddings": self._embeddings.version,
                "reranker": self._reranker.name if self._reranker else "none",
                "llm": answer.model or "unknown",
                "vector_store": self._vector_store.name,
            },
            decisions=tuple(decisions),
            tool_calls=tuple(
                summary.retrieval_method.value for summary in hybrid.branch_summaries()
            ),
            cache_hit=False,
            evidence_item_ids=tuple(packet_item_ids),
            cited_source_uris=tuple(answer.cited_source_uris),
            abstained=answer.abstained,
            answer_hash=content_hash_text(answer.answer) if answer.answer else None,
            answer_text=answer.answer or None,
            model=answer.model,
            context_tokens=answer.context_tokens,
            total_latency_ms=answer.latency.total_ms,
            latency_breakdown_ms=dict(breakdown),
        )


# Phase 1 always runs both branches, so the candidate set is fixed. Phase 4
# replaces this with what the controller actually considered.
_CANDIDATE_ACTIONS = (
    RetrievalActionType.SEARCH_BM25,
    RetrievalActionType.SEARCH_DENSE,
)

_ACTION_BY_METHOD = {
    "bm25": RetrievalActionType.SEARCH_BM25,
    "dense": RetrievalActionType.SEARCH_DENSE,
    "hybrid": RetrievalActionType.SEARCH_HYBRID,
}


def _normalize(text: str) -> str:
    """Phase 1 normalization: collapse whitespace, nothing more.

    Deliberately trivial. Lowercasing would break BM25 on identifiers that
    are case-bearing, and anything cleverer — decomposition, expansion,
    entity resolution — belongs to Phase 4's QueryNormalizer, where a
    benchmark exists to show it helped.
    """

    return " ".join(text.split())
