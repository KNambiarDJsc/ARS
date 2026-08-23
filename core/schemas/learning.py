"""Self-learning plane schemas: trajectories, feedback, labels, and the
versioned policy artifacts the learning loop is allowed to produce.

ARIP learns *parameters and strategy selection*, never its own source code
and never its security posture. The types here encode that boundary
structurally rather than by convention:

- `LearnedPolicyType` (in `core.schemas.enums`) is the complete learnable
  surface — see `learning.boundary` for the guard that enforces it.
- `TrainingLabel` refuses to call itself STRONG unless a strong source
  (correction / human review / verifier / workflow outcome) backs it, so a
  click can never become ground truth.
- `LearnedPolicy` refuses CANARY/ACTIVE status without a recorded human
  approver, so no artifact reaches live traffic unapproved.

`LearningTrajectory` is the Layer-1 record and the reason this module lands
in the foundation rather than in Phase 10: a learning loop can only ever be
as good as the trajectories captured before anyone tried to learn from
them, so Phase 1 writes trajectories even though nothing reads them yet.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import Field, model_validator

from core.schemas.common import ARIPModel
from core.schemas.contract import AnswerContract, VerificationResult
from core.schemas.enums import (
    ControllerType,
    FailureLabel,
    FeedbackSource,
    LearnedPolicyStatus,
    LearnedPolicyType,
    LearningLayer,
    PromotionGate,
    QueryType,
    RetrievalActionType,
    RiskLevel,
    SignalStrength,
)

#: Sources trustworthy enough to ground a STRONG training label on their own.
GROUND_TRUTH_SOURCES: frozenset[FeedbackSource] = frozenset(
    {
        FeedbackSource.USER_CORRECTION,
        FeedbackSource.HUMAN_REVIEW,
        FeedbackSource.VERIFIER,
        FeedbackSource.WORKFLOW_OUTCOME,
    }
)

#: Statuses that put a learned policy in front of a real user's answer.
LIVE_STATUSES: frozenset[LearnedPolicyStatus] = frozenset(
    {LearnedPolicyStatus.CANARY, LearnedPolicyStatus.ACTIVE}
)


class DecisionRecord(ARIPModel):
    """One adaptive decision inside a trajectory.

    This is the record method.txt's RESEARCH-FIRST REQUIREMENT asks for:
    candidate actions, expected information gain, predicted cost, selected
    action, resulting evidence delta, and whether the action actually
    helped. Without `helped` and `observed_evidence_delta` a trajectory is
    an audit log, not a training example.
    """

    step: int = Field(ge=0)
    candidate_actions: tuple[RetrievalActionType, ...] = Field(default_factory=tuple)
    selected_action: RetrievalActionType
    decided_by: str = "deterministic"
    policy_id: str | None = None
    policy_status: LearnedPolicyStatus = LearnedPolicyStatus.ACTIVE
    exploration: bool = False

    expected_information_gain: float | None = None
    predicted_latency_ms: float | None = None
    predicted_cost_usd: float | None = None

    observed_evidence_delta: float | None = None
    observed_latency_ms: float | None = None
    observed_candidate_count: int | None = None
    timed_out: bool = False
    helped: bool | None = None

    @model_validator(mode="after")
    def _shadow_decisions_are_never_executed(self) -> DecisionRecord:
        """A SHADOW policy's decision is recorded, never executed.

        If a shadow decision carries observed outcomes, the shadow branch
        actually ran against the user's request — the exact drift this
        status exists to prevent.
        """

        if self.policy_status is LearnedPolicyStatus.SHADOW and (
            self.observed_evidence_delta is not None or self.helped is not None
        ):
            raise ValueError(
                "shadow decisions must not carry observed outcomes: "
                "a shadow policy's choice is logged, not executed"
            )
        return self


class LearningTrajectory(ARIPModel):
    """The full, replayable machine-learning record of one request.

    One trajectory per `trace_id`. `RetrievalTrace` is the human/debugging
    view of a request; this is the learning view of the same request — both
    are derived from the same `TraceEvent` stream rather than assembled
    independently, so they can never disagree about what happened.
    """

    trace_id: str
    tenant_id: str
    workspace_id: str | None = None
    created_at: datetime

    # --- Request framing ---
    query_type: QueryType = QueryType.UNKNOWN
    risk_level: RiskLevel = RiskLevel.LOW
    controller: ControllerType = ControllerType.FAST_PATH
    contract: AnswerContract | None = None

    # --- What ran ---
    index_generation_id: str | None = None
    component_versions: dict[str, str] = Field(default_factory=dict)
    policy_versions: dict[str, str] = Field(default_factory=dict)
    decisions: tuple[DecisionRecord, ...] = Field(default_factory=tuple)
    tool_calls: tuple[str, ...] = Field(default_factory=tuple)
    cache_hit: bool = False
    cache_key: str | None = None

    # --- What came back ---
    evidence_item_ids: tuple[str, ...] = Field(default_factory=tuple)
    claim_ids: tuple[str, ...] = Field(default_factory=tuple)
    cited_source_uris: tuple[str, ...] = Field(default_factory=tuple)
    verification: VerificationResult | None = None
    abstained: bool = False
    failure_labels: tuple[FailureLabel, ...] = Field(default_factory=tuple)

    # --- The answer body is retention-policy-gated; its hash never is ---
    answer_hash: str | None = None
    answer_text: str | None = None

    # --- Budgets actually consumed ---
    model: str | None = None
    context_tokens: int = Field(default=0, ge=0)
    total_latency_ms: float | None = None
    latency_breakdown_ms: dict[str, float] = Field(default_factory=dict)
    cost_usd: float | None = None

    @property
    def action_count(self) -> int:
        return len(self.decisions)

    @property
    def explored(self) -> bool:
        """True if any decision here was an exploration draw rather than the
        policy's best-known action."""

        return any(d.exploration for d in self.decisions)


class FeedbackEvent(ARIPModel):
    """One observed signal about a past request.

    Feedback is append-only and always tied to a `trace_id`, so every label
    derived from it stays traceable back to the request that produced it.
    """

    id: str
    trace_id: str
    tenant_id: str
    created_at: datetime
    source: FeedbackSource
    strength: SignalStrength

    value: float | None = Field(default=None, ge=-1.0, le=1.0)
    target_evidence_id: str | None = None
    target_claim_id: str | None = None
    correction: str | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _weak_sources_cannot_claim_strength(self) -> FeedbackEvent:
        if self.strength is SignalStrength.STRONG and self.source not in GROUND_TRUTH_SOURCES:
            raise ValueError(
                f"{self.source.value} cannot produce a STRONG signal; strong sources are "
                f"{sorted(s.value for s in GROUND_TRUTH_SOURCES)}"
            )
        return self


class TrainingLabel(ARIPModel):
    """A supervised label extracted from a trajectory plus its feedback.

    Labels are versioned by `dataset_version` so any trained policy can name
    the exact label set it was fitted on (the REPRODUCIBILITY gate).
    """

    id: str
    trace_id: str
    policy_type: LearnedPolicyType
    target: str
    label: float
    strength: SignalStrength
    derived_from: tuple[FeedbackSource, ...] = Field(min_length=1)
    dataset_version: str
    created_at: datetime

    @model_validator(mode="after")
    def _strong_labels_need_a_strong_source(self) -> TrainingLabel:
        """A click is not ground truth.

        Weak interaction signals may shade a label but may never be the
        sole basis for a STRONG one.
        """

        if self.strength is SignalStrength.STRONG and not (
            GROUND_TRUTH_SOURCES & set(self.derived_from)
        ):
            raise ValueError(
                "a STRONG label requires at least one of "
                f"{sorted(s.value for s in GROUND_TRUTH_SOURCES)} in derived_from"
            )
        return self


class PolicyObjective(ARIPModel):
    """The weighted objective a policy was trained against.

    Weights must be non-negative and sum to 1.0 so two candidate policies
    are always scored on the same scale.
    """

    weights: dict[str, float]

    @model_validator(mode="after")
    def _weights_are_a_distribution(self) -> PolicyObjective:
        if not self.weights:
            raise ValueError("objective must define at least one weighted term")
        if any(w < 0 for w in self.weights.values()):
            raise ValueError("objective weights must be non-negative")
        total = sum(self.weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"objective weights must sum to 1.0, got {total}")
        return self


class PolicyConstraints(ARIPModel):
    """Hard limits a policy may never trade away for objective score.

    These are constraints, not objective terms: a candidate that improves
    supported-claim rate while breaching `max_p95_ms` is rejected, not
    scored higher.
    """

    max_p95_ms: int | None = Field(default=None, gt=0)
    max_p99_ms: int | None = Field(default=None, gt=0)
    min_citation_coverage: float = Field(default=0.98, ge=0.0, le=1.0)
    max_unsupported_claim_rate: float = Field(default=0.01, ge=0.0, le=1.0)
    max_cost_usd_per_query: float | None = Field(default=None, gt=0)

    allow_exploration: bool = False
    max_exploration_risk_level: RiskLevel = RiskLevel.LOW
    max_traffic_fraction: float = Field(default=0.0, ge=0.0, le=1.0)


class LearnedPolicy(ARIPModel):
    """An immutable, versioned policy artifact in the registry.

    Never mutate one of these: a retrained router is a new `policy_id` with
    a new `training_data_version`, which is what makes rollback a pointer
    move rather than a retraining job.
    """

    policy_id: str
    policy_type: LearnedPolicyType
    status: LearnedPolicyStatus = LearnedPolicyStatus.DRAFT
    learning_layer: LearningLayer = LearningLayer.SUPERVISED

    training_data_version: str
    features_version: str
    artifact_uri: str | None = None
    artifact_hash: str | None = None

    baseline_policy_id: str | None = None
    candidate_strategies: tuple[str, ...] = Field(default_factory=tuple)
    objective: PolicyObjective
    constraints: PolicyConstraints = Field(default_factory=PolicyConstraints)

    created_at: datetime
    approved_by: str | None = None
    approved_at: datetime | None = None
    rollback_to_policy_id: str | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _live_policies_require_approval(self) -> LearnedPolicy:
        """CANARY and ACTIVE put a learned artifact in front of real answers.

        Both require a recorded approver — the HUMAN_REVIEW gate made
        unforgeable rather than procedural.
        """

        if self.status in LIVE_STATUSES and not self.approved_by:
            raise ValueError(f"status={self.status.value} requires approved_by")
        return self

    @model_validator(mode="after")
    def _canary_requires_a_bounded_slice(self) -> LearnedPolicy:
        if (
            self.status is LearnedPolicyStatus.CANARY
            and self.constraints.max_traffic_fraction <= 0.0
        ):
            raise ValueError("a CANARY policy must declare constraints.max_traffic_fraction > 0")
        return self


class PromotionGateResult(ARIPModel):
    """The outcome of evaluating one gate against a candidate policy."""

    gate: PromotionGate
    passed: bool
    detail: str = ""
    baseline_value: float | None = None
    candidate_value: float | None = None


class PromotionReport(ARIPModel):
    """The complete gate evaluation behind one promotion decision.

    `approved` is derived, never asserted: a report cannot claim approval
    while any gate is failing.
    """

    policy_id: str
    from_status: LearnedPolicyStatus
    target_status: LearnedPolicyStatus
    evaluated_at: datetime
    evaluation_suite_version: str
    gates: tuple[PromotionGateResult, ...] = Field(min_length=1)
    reviewer: str | None = None

    @property
    def failed_gates(self) -> tuple[PromotionGate, ...]:
        return tuple(g.gate for g in self.gates if not g.passed)

    @property
    def approved(self) -> bool:
        if self.failed_gates:
            return False
        return not (self.target_status in LIVE_STATUSES and not self.reviewer)
