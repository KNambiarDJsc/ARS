"""Integration test: the learning-ledger tables round-trip.

The point of these tables landing in the foundation rather than in Phase 10
is that Phase 1 must be able to write a trajectory on day one — so the
schema is verified now, before anything depends on it.
"""

from __future__ import annotations

from datetime import UTC, datetime

from core.schemas import (
    DecisionRecord,
    FeedbackSource,
    LearnedPolicyStatus,
    LearnedPolicyType,
    LearningLayer,
    LearningTrajectory,
    RetrievalActionType,
    SignalStrength,
)
from storage.database.models import (
    FeedbackEventORM,
    LearnedPolicyORM,
    LearningTrajectoryORM,
)

NOW = datetime(2026, 8, 23, tzinfo=UTC)


def test_trajectory_and_feedback_roundtrip(db_session):
    trajectory = LearningTrajectory(
        trace_id="trace-1",
        tenant_id="acme",
        created_at=NOW,
        decisions=(
            DecisionRecord(
                step=0,
                candidate_actions=(
                    RetrievalActionType.SEARCH_BM25,
                    RetrievalActionType.SEARCH_HYBRID,
                ),
                selected_action=RetrievalActionType.SEARCH_HYBRID,
                expected_information_gain=0.42,
                observed_evidence_delta=0.31,
                observed_latency_ms=118.0,
                helped=True,
            ),
        ),
        cited_source_uris=("file:///a.pdf",),
        latency_breakdown_ms={"dense": 42.0, "bm25": 11.0},
        total_latency_ms=118.0,
        context_tokens=1840,
    )

    db_session.add(
        LearningTrajectoryORM(
            trace_id=trajectory.trace_id,
            tenant_id=trajectory.tenant_id,
            created_at=trajectory.created_at,
            query_type=trajectory.query_type.value,
            risk_level=trajectory.risk_level.value,
            controller=trajectory.controller.value,
            decisions=[d.model_dump(mode="json") for d in trajectory.decisions],
            cited_source_uris=list(trajectory.cited_source_uris),
            latency_breakdown_ms=trajectory.latency_breakdown_ms,
            total_latency_ms=trajectory.total_latency_ms,
            context_tokens=trajectory.context_tokens,
        )
    )
    db_session.add(
        FeedbackEventORM(
            id="fb-1",
            trace_id="trace-1",
            tenant_id="acme",
            created_at=NOW,
            source=FeedbackSource.USER_CORRECTION.value,
            strength=SignalStrength.STRONG.value,
            correction="the 2025 figure supersedes the cited one",
        )
    )
    db_session.commit()

    stored = db_session.get(LearningTrajectoryORM, "trace-1")
    assert stored is not None
    assert stored.decisions[0]["selected_action"] == "search_hybrid"
    assert stored.decisions[0]["helped"] is True
    assert stored.latency_breakdown_ms["dense"] == 42.0
    # The answer body is opt-in; nothing wrote it here, so nothing stored it.
    assert stored.answer_text is None

    feedback = db_session.get(FeedbackEventORM, "fb-1")
    assert feedback is not None
    assert feedback.trace_id == stored.trace_id
    assert feedback.source == "user_correction"


def test_learned_policy_registry_roundtrip(db_session):
    db_session.add(
        LearnedPolicyORM(
            policy_id="routing-policy-042",
            policy_type=LearnedPolicyType.RETRIEVAL_ROUTER.value,
            status=LearnedPolicyStatus.SHADOW.value,
            learning_layer=LearningLayer.SUPERVISED.value,
            tenant_id="acme",
            training_data_version="labels-018",
            features_version="features-007",
            candidate_strategies=["bm25", "dense", "hybrid", "graph", "sql"],
            objective={"supported_claim_rate": 0.45, "latency": 0.55},
            constraints={"max_p95_ms": 2500, "min_citation_coverage": 0.98},
            created_at=NOW,
        )
    )
    db_session.commit()

    stored = db_session.get(LearnedPolicyORM, "routing-policy-042")
    assert stored is not None
    assert stored.status == "shadow"
    assert stored.approved_by is None
    assert "hybrid" in stored.candidate_strategies
    assert stored.constraints["max_p95_ms"] == 2500
