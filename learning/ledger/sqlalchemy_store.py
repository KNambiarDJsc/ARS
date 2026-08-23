"""SQLAlchemy-backed learning ledger.

The Layer-1 implementation, and the one learning-plane piece that ships in
Phase 1 rather than Phase 10. The reason is stated in Addendum A of
`method.txt` and bears repeating at the implementation: **trajectories
cannot be backfilled**. Every request answered before capture exists is a
training example permanently lost, and no amount of later work recovers it.

The hard rule this class implements, from `TrajectoryStore`: *writing a
trajectory must never fail a user's request*. A ledger write is bookkeeping
about an answer that has already been produced. Letting it raise would turn
an outage in the learning plane into an outage in the request path — the
learning plane observing the system, not participating in it, is the whole
point of the boundary.

So `append` catches everything, logs it, and returns. That is deliberate
and it is the one place in this codebase where a bare `except Exception`
is the correct behaviour rather than a shortcut.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from core.config import Settings, get_settings
from core.schemas.learning import FeedbackEvent, LearningTrajectory
from core.telemetry import get_logger
from learning.ledger.base import TrajectoryStore
from storage.database.models import FeedbackEventORM, LearningTrajectoryORM

logger = get_logger(__name__)


class SqlAlchemyTrajectoryStore(TrajectoryStore):
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings or get_settings()

    async def append(self, trajectory: LearningTrajectory) -> None:
        if not self._settings.learning_ledger_enabled:
            return

        try:
            with self._session_factory() as session:
                session.merge(_to_orm(trajectory, self._settings))
                session.commit()
        except Exception as exc:
            # Never re-raise: see the module docstring. The metric is the
            # alert; the user's answer is already correct and already sent.
            logger.error(
                "arip.learning.trajectory_write_failed",
                trace_id=trajectory.trace_id,
                error=str(exc),
            )

    async def append_feedback(self, feedback: FeedbackEvent) -> None:
        if not self._settings.learning_ledger_enabled:
            return

        try:
            with self._session_factory() as session:
                session.merge(
                    FeedbackEventORM(
                        id=feedback.id,
                        trace_id=feedback.trace_id,
                        tenant_id=feedback.tenant_id,
                        created_at=feedback.created_at,
                        source=feedback.source.value,
                        strength=feedback.strength.value,
                        value=feedback.value,
                        target_evidence_id=feedback.target_evidence_id,
                        target_claim_id=feedback.target_claim_id,
                        correction=feedback.correction,
                        notes=feedback.notes,
                    )
                )
                session.commit()
        except Exception as exc:
            logger.error(
                "arip.learning.feedback_write_failed",
                trace_id=feedback.trace_id,
                error=str(exc),
            )

    async def get(self, trace_id: str, tenant_id: str) -> LearningTrajectory | None:
        with self._session_factory() as session:
            orm = session.get(LearningTrajectoryORM, trace_id)
            if orm is None or orm.tenant_id != tenant_id:
                return None
            return _from_orm(orm)

    async def iter_trajectories(
        self,
        tenant_id: str,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> AsyncIterator[LearningTrajectory]:
        with self._session_factory() as session:
            stmt = (
                select(LearningTrajectoryORM)
                .where(LearningTrajectoryORM.tenant_id == tenant_id)
                .order_by(LearningTrajectoryORM.created_at)
            )
            if since is not None:
                stmt = stmt.where(LearningTrajectoryORM.created_at >= since)
            if until is not None:
                stmt = stmt.where(LearningTrajectoryORM.created_at <= until)

            for row in session.execute(stmt).scalars():
                yield _from_orm(row)

    async def iter_feedback(self, trace_id: str, tenant_id: str) -> AsyncIterator[FeedbackEvent]:
        with self._session_factory() as session:
            stmt = (
                select(FeedbackEventORM)
                .where(FeedbackEventORM.trace_id == trace_id)
                .where(FeedbackEventORM.tenant_id == tenant_id)
                .order_by(FeedbackEventORM.created_at)
            )
            for row in session.execute(stmt).scalars():
                yield FeedbackEvent.model_validate(
                    {
                        "id": row.id,
                        "trace_id": row.trace_id,
                        "tenant_id": row.tenant_id,
                        "created_at": row.created_at,
                        "source": row.source,
                        "strength": row.strength,
                        "value": row.value,
                        "target_evidence_id": row.target_evidence_id,
                        "target_claim_id": row.target_claim_id,
                        "correction": row.correction,
                        "notes": row.notes,
                    }
                )


def _to_orm(trajectory: LearningTrajectory, settings: Settings) -> LearningTrajectoryORM:
    return LearningTrajectoryORM(
        trace_id=trajectory.trace_id,
        tenant_id=trajectory.tenant_id,
        workspace_id=trajectory.workspace_id,
        created_at=trajectory.created_at,
        query_type=trajectory.query_type.value,
        risk_level=trajectory.risk_level.value,
        controller=trajectory.controller.value,
        index_generation_id=trajectory.index_generation_id,
        contract=trajectory.contract.model_dump(mode="json") if trajectory.contract else {},
        component_versions=dict(trajectory.component_versions),
        policy_versions=dict(trajectory.policy_versions),
        decisions=[decision.model_dump(mode="json") for decision in trajectory.decisions],
        tool_calls=list(trajectory.tool_calls),
        cache_hit=trajectory.cache_hit,
        cache_key=trajectory.cache_key,
        evidence_item_ids=list(trajectory.evidence_item_ids),
        claim_ids=list(trajectory.claim_ids),
        cited_source_uris=list(trajectory.cited_source_uris),
        verification=(
            trajectory.verification.model_dump(mode="json") if trajectory.verification else None
        ),
        abstained=trajectory.abstained,
        failure_labels=[label.value for label in trajectory.failure_labels],
        answer_hash=trajectory.answer_hash,
        # The hash is always stored; the body only when the tenant's
        # retention policy allows it. Storing answers by default would make
        # the ledger a copy of everything anyone ever asked and was told.
        answer_text=(trajectory.answer_text if settings.learning_store_answer_text else None),
        model=trajectory.model,
        context_tokens=trajectory.context_tokens,
        total_latency_ms=trajectory.total_latency_ms,
        latency_breakdown_ms=dict(trajectory.latency_breakdown_ms),
        cost_usd=trajectory.cost_usd,
    )


def _from_orm(orm: LearningTrajectoryORM) -> LearningTrajectory:
    return LearningTrajectory.model_validate(
        {
            "trace_id": orm.trace_id,
            "tenant_id": orm.tenant_id,
            "workspace_id": orm.workspace_id,
            "created_at": orm.created_at,
            "query_type": orm.query_type,
            "risk_level": orm.risk_level,
            "controller": orm.controller,
            "contract": orm.contract or None,
            "index_generation_id": orm.index_generation_id,
            "component_versions": orm.component_versions or {},
            "policy_versions": orm.policy_versions or {},
            "decisions": orm.decisions or [],
            "tool_calls": tuple(orm.tool_calls or ()),
            "cache_hit": orm.cache_hit,
            "cache_key": orm.cache_key,
            "evidence_item_ids": tuple(orm.evidence_item_ids or ()),
            "claim_ids": tuple(orm.claim_ids or ()),
            "cited_source_uris": tuple(orm.cited_source_uris or ()),
            "verification": orm.verification,
            "abstained": orm.abstained,
            "failure_labels": tuple(orm.failure_labels or ()),
            "answer_hash": orm.answer_hash,
            "answer_text": orm.answer_text,
            "model": orm.model,
            "context_tokens": orm.context_tokens,
            "total_latency_ms": orm.total_latency_ms,
            "latency_breakdown_ms": orm.latency_breakdown_ms or {},
            "cost_usd": orm.cost_usd,
        }
    )
