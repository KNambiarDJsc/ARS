# ARS self-learning architecture

Canonical spec for the learning plane. `method.txt` remains the canonical
architecture spec overall; this document expands what `method.txt` calls
PHASE 10 — LEARNED RETRIEVAL POLICY into a full feedback → training →
evaluation → registry → rollback loop, and states which parts of it must
start earlier than Phase 10.

## Where the system actually stands

ARS today is designed to be **adaptive, not self-learning**.

It adapts at runtime — selecting retrieval branches, changing strategy when
evidence is insufficient, stopping when evidence gain is low, escalating
from fast to deep paths, falling back when tools fail. That is runtime
control logic, and it is what Phases 4–8 build.

It does not learn. Nothing yet turns production outcomes into new routing
weights, chunking defaults, reranker behavior, model selection, or stopping
policies. Becoming self-learning requires the explicit loop below.

## What ARS is allowed to learn

ARS learns **parameters and strategy selection**. It never rewrites its own
source code and never edits its own security posture.

**Learnable** (this list is exactly `LearnedPolicyType` in
`core/schemas/enums.py` — widening it is an ADR-worthy decision):

- query-type and risk classification
- retrieval-branch selection
- BM25 / dense / graph / SQL / PostGIS fusion weights
- chunking and parent-expansion defaults
- reranker selection and cutoff
- context compression
- model routing
- evidence-delta stopping thresholds
- abstention calibration
- cache eligibility and TTL
- expected latency and cost estimates

**Never learnable** (`IMMUTABLE_CONTROLS` in `learning/boundary.py`):
tenant permissions, workspace isolation, tool capabilities, approval
requirements, Action Gate rules, source authority rules, audit retention,
safety policy, Policy Engine rules, RBAC. These stay versioned,
human-approved controls. The learning loop may **recommend** a change to
one and must never **apply** one.

`assert_learnable()` enforces this at every entry point that accepts a
policy target from outside the process. A boundary that a learned component
could influence is not a boundary — this is the same reasoning that keeps
the Policy Kernel free of LangGraph and LLMs
(`docs/decisions/003-policy-kernel-is-not-langgraph.md`).

## The loop

```
Request + answer contract
        ↓
Runtime decision and evidence trace
        ↓
Answer, citations, verifier result, user/workflow outcome
        ↓
Feedback and label extraction
        ↓
Offline training/evaluation dataset
        ↓
Candidate policy/model/index configuration
        ↓
Replay benchmark + adversarial tests
        ↓
Shadow deployment
        ↓
Canary deployment
        ↓
Approved registry version or automatic rollback
```

## What ARS learns from

Every request produces one `LearningTrajectory` (`core/schemas/learning.py`,
persisted to `learning_trajectories`): query class, contract, selected path,
retrieval branches, candidate ranks, evidence IDs, claims, citations,
verification result, latency breakdown, context tokens, model, tool calls,
cache decisions, answer hash, and — when available — the user correction and
downstream outcome.

`RetrievalTrace` is the human/debugging view of a request; `LearningTrajectory`
is the machine-learning view. Both derive from the same `TraceEvent` stream,
so they can never disagree about what happened.

| Signal | Example | Learning use |
|---|---|---|
| Explicit feedback | User accepts, rejects, edits, or rates an answer | Answer and evidence quality |
| Citation interaction | User opens or ignores a citation | Citation usefulness and ranking |
| Correction | User supplies the correct value or source | Hard labels and conflict resolution |
| Workflow outcome | Case resolved, ticket reopened, action approved | End-to-end utility |
| Retrieval trace | Relevant result appeared at rank 37 | Ranker and fusion training |
| Verification result | Claim unsupported or stale | Abstention and source weighting |
| Latency | Branch timed out or exceeded budget | Routing and timeout prediction |
| Cost | Token/model/tool expenditure | Cost-aware routing |
| Human review | Expert marks a claim supported/unsupported | High-quality evaluation labels |

**A click is not ground truth.** Weak signals (clicks, short dwell) may
shade a label but may never be the sole basis for a strong one. This is
enforced, not documented: `FeedbackEvent` refuses `STRONG` from a weak
source, and `TrainingLabel` refuses `STRONG` unless a correction, human
review, verifier result, or workflow outcome appears in `derived_from`.

## Learning layers

Layers are cumulative. A higher layer is not enabled for a policy target
until the layer below it produces trustworthy data for that target.

**Layer 1 — Telemetry and memory.** The first required layer. Store
trajectories, failure categories, source corrections, benchmark cases, and
approved decisions. The system improves through better observability alone,
before any model is trained.

**Layer 2 — Deterministic adaptation.** Counts and calibrated statistics
adjust safe parameters: cache TTL, timeout estimates, branch eligibility,
query-type thresholds, fallback ordering. Enforce minimum sample sizes
(`LEARNING_MIN_SAMPLES_FOR_ADAPTATION`, default 200) and confidence
intervals. Never update on one anomalous request.

**Layer 3 — Supervised ranking and classification.** Train small local
models or lightweight rankers on accepted/rejected evidence, query classes,
unsupported claims, and known answer contracts. Keep the base retrieval
branches transparent so model errors stay diagnosable.

**Layer 4 — Contextual bandit routing.** Choose among retrieval strategies
or model routes where the action space is bounded and rewards observable.
Context: query type, corpus size, language, risk, latency budget,
historical branch performance. Reward combines supported-claim rate,
citation quality, latency, cost, and abstention correctness. Exploration
runs in shadow or low-risk traffic first; high-risk and action-generating
requests use the conservative policy with no uncontrolled exploration
(`exploration_allowed()` in `learning/boundary.py`).

**Layer 5 — Index and chunking evolution.** Run competing chunkers,
embeddings, graph projections, and rerankers against fixed corpora. Promote
only after a benchmark shows improvement across recall, citation coverage,
p95 latency, memory, and failure cases. Preserve old index generations for
rollback and reproducibility (`IndexGeneration` already models this).

**Layer 6 — Outcome optimization.** Learn which answers and recommendations
actually reduce review time, reopen rates, errors, or operational cost. The
highest-value layer, and the one requiring customer-specific outcome
instrumentation and explicit privacy controls.

## Policy registry

Every learned policy is an immutable, versioned artifact (`LearnedPolicy` →
`learned_policies`). A retrained router is a **new** `policy_id`, never an
update in place — which is what makes rollback a pointer move rather than a
retraining job.

```json
{
  "policy_id": "routing-policy-042",
  "policy_type": "retrieval_router",
  "training_data_version": "labels-018",
  "features_version": "features-007",
  "candidate_strategies": ["bm25", "dense", "hybrid", "graph", "sql"],
  "objective": {
    "supported_claim_rate": 0.45,
    "citation_coverage": 0.25,
    "latency": 0.20,
    "cost": 0.10
  },
  "constraints": {
    "max_p95_ms": 2500,
    "min_citation_coverage": 0.98,
    "max_unsupported_claim_rate": 0.01
  },
  "status": "shadow|canary|active|rejected|rolled_back",
  "approved_by": "human-or-governance-service",
  "created_at": "2026-08-22T00:00:00Z"
}
```

Objective weights must be non-negative and sum to 1.0, so two candidates
are always scored on the same scale. Constraints are **not** objective
terms: a candidate that improves supported-claim rate while breaching
`max_p95_ms` is rejected, not scored higher.

`CANARY` and `ACTIVE` both require a recorded `approved_by`, and a `CANARY`
must declare a bounded `max_traffic_fraction`. Both are validator-enforced,
so an unapproved artifact cannot reach live traffic even by mistake.

## Promotion gates

A candidate is promoted only when every applicable gate passes.
`PromotionReport.approved` is derived from the collected gate results, never
asserted — a report cannot claim approval while a gate is failing.

| Gate | Requirement |
|---|---|
| Offline quality | No regression on supported-claim rate, citation coverage, required Recall@K |
| Safety | No permission leakage or unauthorized action path |
| Reliability | No unacceptable increase in timeout, error, or abstention failures |
| Latency | p95 and p99 remain within the answer-contract budget |
| Cost | Cost increase justified by measured quality or outcome improvement |
| Robustness | Passes adversarial, stale-source, conflict, and unanswerable cases |
| Reproducibility | Dataset, code, model, index, and policy versions recorded |
| Human review | Required for high-risk, policy, action, or production-default changes |

A gate that cannot be evaluated — missing baseline, missing suite,
insufficient sample size — returns `passed=False` with the reason, never
`passed=True` by default.

## Self-healing versus self-learning

**Self-healing** is safe bounded recovery: retry a failed branch, switch
retrieval strategy, invalidate a stale cache, rebuild a corrupted
projection, return a verified partial answer. It changes *this* request.

**Self-learning** changes *future* behavior using accumulated evidence.

Keep the mechanisms separate so operational recovery cannot silently become
policy drift. A fallback firing 10,000 times is a signal for the learning
loop to examine — it is never itself a policy change.

## Deployment modes

`LEARNING_MODE` (`core/config/settings.py`) gates how much authority learned
policies have over the request path:

- `deterministic` (default) — the hand-written policy decides. Learned
  artifacts are ignored even if the registry has an active one.
- `shadow` — the learned policy runs beside the baseline; its decisions are
  recorded and never executed. `DecisionRecord` rejects a shadow decision
  that carries observed outcomes, because that would mean the shadow branch
  actually ran against the user's request.
- `canary` — serves a bounded traffic slice.
- `active` — serves unshadowed.

Raising this is an explicit operational decision, never a side effect of
training something. `LEARNING_LEDGER_ENABLED` is separate and defaults to
on: recording is always safe, serving is not.

## Recommended implementation order

Start with a **learning ledger, not reinforcement learning.**

1. Record every trajectory (Phase 1 — see below).
2. Build labels from evidence verification, user corrections, and benchmark
   judgments.
3. Train an offline router on those labels.
4. Run it in **shadow** beside the deterministic router.
5. Promote only when it beats the baseline on a fixed evaluation suite
   without violating latency or safety constraints.

First production learning targets: query-path selection, reranker
eligibility, cache policy, and evidence-delta stopping. Delay learned
chunking and end-to-end answer optimization until the corpus and labels are
mature.

## Why part of this lands before Phase 10

**Layer 1 is a Phase 1 requirement, not a Phase 10 one.** Trajectories
cannot be backfilled. A learning loop can only ever be as good as the
history captured before anyone tried to learn from it, so the ledger schema
and tables ship in the foundation and Phase 1 writes to them even though
nothing reads them until Phase 10.

Concretely, Phase 1 must write a `LearningTrajectory` per query alongside
the `RetrievalTrace` it already owes. Phase 4 populates `controller`,
`query_type`, and `risk_level`; Phase 6 populates `evidence_item_ids` and
`claim_ids`; Phase 7 populates per-decision `observed_evidence_delta` and
`helped`. Each phase fills its own columns of a record that exists from the
start.

## Business value

Self-learning gives ARS a compounding advantage: every request can improve
routing, retrieval, verification, latency prediction, and domain policy
recommendations while the customer retains control of private data. The
product improves without requiring a frontier model or uncontrolled
autonomous behavior.

The commercial promise must be measurable improvement over time — fewer
unsupported answers, faster evidence retrieval, lower inference cost, fewer
repeated reviews, better workflow outcomes. Do not promise that ARS "learns
everything automatically". Promise **governed, auditable improvement**.
