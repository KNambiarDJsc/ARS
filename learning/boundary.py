"""The learnable/immutable boundary — deterministic, no LLM, no ML.

This module is the mechanical answer to "what is ARIP allowed to learn?".
It is plain Python with no model dependency for the same reason the Policy
Kernel is (see `docs/decisions/003-policy-kernel-is-not-langgraph.md`): a
boundary that a learned component could itself influence is not a boundary.

Learnable: retrieval routing, fusion weights, chunking defaults, reranker
selection, context compression, model routing, stopping thresholds,
abstention calibration, cache policy, latency/cost estimates, and the query
and risk classifiers.

Never learnable: tenant permissions, tool capabilities, approval
requirements, source authority rules, audit retention, and safety policy.
Those are versioned, human-approved controls; the learning loop may
*recommend* a change to them and must never apply one.
"""

from __future__ import annotations

from core.schemas.enums import LearnedPolicyStatus, LearnedPolicyType, RiskLevel

#: Every target the learning loop may write. Identical to `LearnedPolicyType`
#: by construction — adding a member there is the *only* way to widen the
#: learnable surface, and doing so is an ADR-worthy decision.
LEARNABLE_TARGETS: frozenset[LearnedPolicyType] = frozenset(LearnedPolicyType)

#: Controls the learning loop may never write, by name. These are not
#: `LearnedPolicyType` members and must never become ones; the constant
#: exists so a violation fails with a specific message instead of a generic
#: "unknown policy type".
IMMUTABLE_CONTROLS: frozenset[str] = frozenset(
    {
        "tenant_permissions",
        "workspace_isolation",
        "tool_capabilities",
        "approval_requirements",
        "action_gate_rules",
        "source_authority_rules",
        "audit_retention",
        "safety_policy",
        "policy_engine_rules",
        "rbac",
    }
)

#: Risk levels at which uncontrolled exploration is never acceptable —
#: high-risk and action-generating requests use the conservative policy.
NO_EXPLORATION_RISK_LEVELS: frozenset[RiskLevel] = frozenset({RiskLevel.HIGH, RiskLevel.CRITICAL})


class LearningBoundaryViolation(Exception):
    """Raised when the learning loop tries to write outside its surface."""


def assert_learnable(target: str | LearnedPolicyType) -> LearnedPolicyType:
    """Return `target` as a `LearnedPolicyType`, or refuse it.

    Call this at every entry point that accepts a policy target from
    outside the process (API payload, CLI argument, training config) —
    never trust the caller to have checked.
    """

    if isinstance(target, LearnedPolicyType):
        return target

    normalized = target.strip().lower()
    if normalized in IMMUTABLE_CONTROLS:
        raise LearningBoundaryViolation(
            f"'{normalized}' is a human-approved control and can never be learned; "
            "the learning loop may recommend a change to it but must not apply one"
        )
    try:
        return LearnedPolicyType(normalized)
    except ValueError as exc:
        raise LearningBoundaryViolation(
            f"'{target}' is not a learnable policy target; learnable targets are "
            f"{sorted(t.value for t in LEARNABLE_TARGETS)}"
        ) from exc


def exploration_allowed(risk_level: RiskLevel, status: LearnedPolicyStatus) -> bool:
    """Whether a policy at `status` may explore on a request at `risk_level`.

    Exploration is a live experiment on someone's answer. SHADOW never
    touches the served answer so it may always explore; CANARY may explore
    only on low/medium-risk traffic; ACTIVE serves the best-known action
    and never explores.
    """

    if status is LearnedPolicyStatus.SHADOW:
        return True
    if status is not LearnedPolicyStatus.CANARY:
        return False
    return risk_level not in NO_EXPLORATION_RISK_LEVELS
