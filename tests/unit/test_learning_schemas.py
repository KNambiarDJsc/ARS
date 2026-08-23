"""Tests for the self-learning plane.

These are boundary tests, not shape tests: each one pins a rule from
`docs/self-learning.md` that must hold before any model is ever trained —
weak signals cannot become ground truth, unapproved artifacts cannot serve
traffic, shadow decisions cannot execute, and the immutable controls stay
immutable.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from core.schemas import (
    DecisionRecord,
    FeedbackEvent,
    FeedbackSource,
    LearnedPolicy,
    LearnedPolicyStatus,
    LearnedPolicyType,
    LearningTrajectory,
    PolicyConstraints,
    PolicyObjective,
    PromotionGate,
    PromotionGateResult,
    PromotionReport,
    RetrievalActionType,
    RiskLevel,
    SignalStrength,
    TrainingLabel,
)
from learning.boundary import (
    IMMUTABLE_CONTROLS,
    LearningBoundaryViolation,
    assert_learnable,
    exploration_allowed,
)

NOW = datetime(2026, 8, 23, tzinfo=UTC)


def _objective() -> PolicyObjective:
    return PolicyObjective(
        weights={
            "supported_claim_rate": 0.45,
            "citation_coverage": 0.25,
            "latency": 0.20,
            "cost": 0.10,
        }
    )


def _policy(**overrides) -> LearnedPolicy:
    defaults = dict(
        policy_id="routing-policy-042",
        policy_type=LearnedPolicyType.RETRIEVAL_ROUTER,
        training_data_version="labels-018",
        features_version="features-007",
        objective=_objective(),
        created_at=NOW,
    )
    defaults.update(overrides)
    return LearnedPolicy(**defaults)


# --- The learnable/immutable boundary ---------------------------------------


def test_every_learnable_target_resolves():
    for target in LearnedPolicyType:
        assert assert_learnable(target.value) is target


@pytest.mark.parametrize("control", sorted(IMMUTABLE_CONTROLS))
def test_immutable_controls_are_never_learnable(control):
    with pytest.raises(LearningBoundaryViolation, match="human-approved control"):
        assert_learnable(control)


def test_unknown_target_is_refused_not_guessed():
    with pytest.raises(LearningBoundaryViolation):
        assert_learnable("rewrite_own_source_code")


def test_active_policies_never_explore_and_canary_never_explores_on_high_risk():
    assert exploration_allowed(RiskLevel.HIGH, LearnedPolicyStatus.SHADOW) is True
    assert exploration_allowed(RiskLevel.LOW, LearnedPolicyStatus.CANARY) is True
    assert exploration_allowed(RiskLevel.HIGH, LearnedPolicyStatus.CANARY) is False
    assert exploration_allowed(RiskLevel.CRITICAL, LearnedPolicyStatus.CANARY) is False
    assert exploration_allowed(RiskLevel.LOW, LearnedPolicyStatus.ACTIVE) is False


# --- Signal strength: a click is not ground truth ---------------------------


def test_citation_click_cannot_be_a_strong_signal():
    with pytest.raises(ValidationError, match="cannot produce a STRONG signal"):
        FeedbackEvent(
            id="fb-1",
            trace_id="t-1",
            tenant_id="acme",
            created_at=NOW,
            source=FeedbackSource.CITATION_INTERACTION,
            strength=SignalStrength.STRONG,
        )


def test_citation_click_is_fine_as_a_weak_signal():
    event = FeedbackEvent(
        id="fb-1",
        trace_id="t-1",
        tenant_id="acme",
        created_at=NOW,
        source=FeedbackSource.CITATION_INTERACTION,
        strength=SignalStrength.WEAK,
        value=0.4,
    )
    assert event.strength is SignalStrength.WEAK


def test_strong_label_requires_a_strong_source_behind_it():
    with pytest.raises(ValidationError, match="STRONG label requires"):
        TrainingLabel(
            id="lbl-1",
            trace_id="t-1",
            policy_type=LearnedPolicyType.RETRIEVAL_ROUTER,
            target="hybrid",
            label=1.0,
            strength=SignalStrength.STRONG,
            derived_from=(FeedbackSource.CITATION_INTERACTION,),
            dataset_version="labels-018",
            created_at=NOW,
        )


def test_weak_signals_may_accompany_a_strong_source():
    label = TrainingLabel(
        id="lbl-1",
        trace_id="t-1",
        policy_type=LearnedPolicyType.RETRIEVAL_ROUTER,
        target="hybrid",
        label=1.0,
        strength=SignalStrength.STRONG,
        derived_from=(FeedbackSource.CITATION_INTERACTION, FeedbackSource.HUMAN_REVIEW),
        dataset_version="labels-018",
        created_at=NOW,
    )
    assert label.strength is SignalStrength.STRONG


def test_label_must_name_where_it_came_from():
    with pytest.raises(ValidationError):
        TrainingLabel(
            id="lbl-1",
            trace_id="t-1",
            policy_type=LearnedPolicyType.RETRIEVAL_ROUTER,
            target="hybrid",
            label=1.0,
            strength=SignalStrength.WEAK,
            derived_from=(),
            dataset_version="labels-018",
            created_at=NOW,
        )


# --- Policy artifacts -------------------------------------------------------


def test_objective_weights_must_sum_to_one():
    with pytest.raises(ValidationError, match="sum to 1.0"):
        PolicyObjective(weights={"supported_claim_rate": 0.9, "latency": 0.4})


def test_objective_weights_must_be_non_negative():
    with pytest.raises(ValidationError, match="non-negative"):
        PolicyObjective(weights={"supported_claim_rate": 1.2, "latency": -0.2})


@pytest.mark.parametrize("status", [LearnedPolicyStatus.CANARY, LearnedPolicyStatus.ACTIVE])
def test_live_policies_require_a_recorded_approver(status):
    with pytest.raises(ValidationError, match="requires approved_by"):
        _policy(
            status=status,
            constraints=PolicyConstraints(max_traffic_fraction=0.05),
        )


def test_shadow_and_draft_need_no_approver():
    assert _policy(status=LearnedPolicyStatus.SHADOW).approved_by is None
    assert _policy().status is LearnedPolicyStatus.DRAFT


def test_canary_must_declare_a_bounded_traffic_slice():
    with pytest.raises(ValidationError, match="max_traffic_fraction"):
        _policy(status=LearnedPolicyStatus.CANARY, approved_by="governance")


def test_approved_canary_with_a_slice_is_valid():
    policy = _policy(
        status=LearnedPolicyStatus.CANARY,
        approved_by="governance",
        approved_at=NOW,
        constraints=PolicyConstraints(max_p95_ms=2500, max_traffic_fraction=0.05),
    )
    assert policy.constraints.max_traffic_fraction == 0.05


def test_policy_artifacts_are_immutable():
    policy = _policy()
    with pytest.raises(ValidationError):
        policy.status = LearnedPolicyStatus.ACTIVE  # type: ignore[misc]


# --- Promotion --------------------------------------------------------------


def _gate(gate: PromotionGate, passed: bool = True) -> PromotionGateResult:
    return PromotionGateResult(gate=gate, passed=passed)


def _report(**overrides) -> PromotionReport:
    defaults = dict(
        policy_id="routing-policy-042",
        from_status=LearnedPolicyStatus.SHADOW,
        target_status=LearnedPolicyStatus.CANARY,
        evaluated_at=NOW,
        evaluation_suite_version="suite-003",
        gates=tuple(_gate(g) for g in PromotionGate),
        reviewer="governance",
    )
    defaults.update(overrides)
    return PromotionReport(**defaults)


def test_report_with_all_gates_passing_and_a_reviewer_is_approved():
    assert _report().approved is True
    assert _report().failed_gates == ()


def test_one_failing_gate_blocks_promotion():
    gates = tuple(_gate(g, passed=g is not PromotionGate.LATENCY) for g in PromotionGate)
    report = _report(gates=gates)
    assert report.approved is False
    assert report.failed_gates == (PromotionGate.LATENCY,)


def test_going_live_without_a_reviewer_is_not_approved():
    report = _report(target_status=LearnedPolicyStatus.ACTIVE, reviewer=None)
    assert report.approved is False


def test_promotion_to_shadow_needs_no_reviewer():
    report = _report(
        from_status=LearnedPolicyStatus.DRAFT,
        target_status=LearnedPolicyStatus.SHADOW,
        reviewer=None,
    )
    assert report.approved is True


# --- Trajectories -----------------------------------------------------------


def test_shadow_decision_cannot_carry_observed_outcomes():
    with pytest.raises(ValidationError, match="shadow decisions"):
        DecisionRecord(
            step=0,
            selected_action=RetrievalActionType.SEARCH_DENSE,
            policy_status=LearnedPolicyStatus.SHADOW,
            observed_evidence_delta=0.31,
        )


def test_trajectory_reports_action_count_and_exploration():
    trajectory = LearningTrajectory(
        trace_id="t-1",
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
                helped=True,
            ),
            DecisionRecord(
                step=1,
                selected_action=RetrievalActionType.SEARCH_NEIGHBORS,
                exploration=True,
                observed_evidence_delta=0.02,
                helped=False,
            ),
        ),
    )
    assert trajectory.action_count == 2
    assert trajectory.explored is True


def test_trajectory_without_exploration_reports_false():
    trajectory = LearningTrajectory(
        trace_id="t-2",
        tenant_id="acme",
        created_at=NOW,
        decisions=(DecisionRecord(step=0, selected_action=RetrievalActionType.SEARCH_BM25),),
    )
    assert trajectory.explored is False
