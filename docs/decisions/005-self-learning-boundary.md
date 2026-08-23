# 005 — What ARS may learn, and what it may never learn

Status: Accepted (learning loop itself is Phase 10; the boundary, the
schemas, and the ledger tables are recorded and shipped now, before any
trajectory is ever written)

## Decision

ARS becomes self-learning by learning **parameters and strategy
selection** — never by rewriting its own source code and never by editing
its own security posture.

**Learnable.** The complete surface is the `LearnedPolicyType` enum
(`core/schemas/enums.py`): query/risk classification, retrieval-branch
selection, fusion weights, chunking defaults, reranker selection, context
compression, model routing, evidence-delta stopping thresholds, abstention
calibration, cache policy, and latency/cost estimates. Adding a member to
that enum is the only way to widen the surface, and doing so requires a new
ADR.

**Never learnable.** `IMMUTABLE_CONTROLS` (`learning/boundary.py`): tenant
permissions, workspace isolation, tool capabilities, approval requirements,
Action Gate rules, source authority rules, audit retention, safety policy,
Policy Engine rules, RBAC. The learning loop may recommend a change to one
of these; it may never apply one.

Four rules are enforced by validators rather than by convention, because a
convention that only holds while everyone remembers it is not a boundary:

1. `assert_learnable()` refuses any target outside `LearnedPolicyType`, and
   refuses an immutable control with a specific message rather than a
   generic "unknown type".
2. `FeedbackEvent` / `TrainingLabel` refuse a `STRONG` signal or label
   unless a correction, human review, verifier result, or workflow outcome
   backs it. A click can never become ground truth.
3. `LearnedPolicy` refuses `CANARY`/`ACTIVE` status without a recorded
   `approved_by`, and refuses a `CANARY` without a bounded
   `max_traffic_fraction`.
4. `DecisionRecord` refuses a `SHADOW` decision that carries observed
   outcomes — that would mean the shadow branch actually executed against a
   user's request.

`PromotionReport.approved` is a derived property, not a settable field, so
nothing can declare itself promotable while a gate is failing.

## Why the ledger ships in the foundation

`method.txt` puts the learned retrieval policy in Phase 10. Layer 1 of the
loop — trajectory capture — cannot wait for Phase 10, because **trajectories
cannot be backfilled**. Every request that runs before capture exists is a
training example permanently lost. So `core/schemas/learning.py`, the
`learning_trajectories` / `feedback_events` / `learned_policies` tables, and
the `learning/` interfaces land now, and Phase 1 writes trajectories that
nothing reads until Phase 10.

This is the same argument that put `Provenance` in the Phase 0 schema set
rather than in the Evidence Ledger phase: the expensive thing is not the
consumer, it is the record.

## Why deterministic mode is the default

`LEARNING_MODE=deterministic` ships as the default and `LEARNING_LEDGER_ENABLED=true`
does too. Recording is always safe; serving is not. Raising `LEARNING_MODE`
is an explicit operational decision, so training a policy can never — by
itself — change what a user sees.

## Why self-healing stays separate from self-learning

Self-healing is bounded recovery within one request (retry a branch, switch
strategy, invalidate a stale cache, return a verified partial answer).
Self-learning changes future behavior. Keeping them separate prevents
operational recovery from silently becoming policy drift: a fallback that
fires 10,000 times is a signal for the learning loop to examine, never a
policy change in itself.

## Consequences

- The learning plane can be unit-tested with no model, no training run, and
  no data — the boundary tests in `tests/unit/test_learning_schemas.py` run
  in milliseconds and would fail loudly if someone widened the surface.
- Phase 1 owes one extra artifact per query (`LearningTrajectory` beside
  `RetrievalTrace`). Phases 4/6/7 each fill their own columns of a record
  that already exists.
- Rollback is a registry pointer move, because artifacts are immutable and
  a retrained policy is always a new `policy_id`.
- `learning/` may not import controllers, retrievers, or model adapters:
  learning observes the system and publishes to a registry; it never
  reaches into the request path.

## Alternatives rejected

**Wait until Phase 10 to design any of this.** Rejected: the ledger would
start empty at exactly the moment its history became valuable.

**Let the learning loop tune policy thresholds too** (e.g. "learn the right
approval threshold for high-risk actions"). Rejected: those thresholds are
the control, and a control tuned by the thing it governs is not a control.

**Reinforcement learning first.** Rejected in favor of the ledger →
supervised → shadow → canary order in `docs/self-learning.md`. RL over
retrieval trajectories without trustworthy labels optimizes the reward
proxy, which here would mean optimizing for a click.
