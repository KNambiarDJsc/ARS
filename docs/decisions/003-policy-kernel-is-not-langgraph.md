# 003 — LangGraph is orchestration only; the Policy Kernel is not LangGraph

Status: Accepted (applies starting Phase 4/5, recorded now to fix the
boundary before any controller code is written)

## Decision

LangGraph (when introduced in Phase 4) is used strictly for state
management, bounded orchestration, checkpointing, and workflow transitions
between controller states (ANALYZE → PLAN → RETRIEVE → ... → TERMINATE).

The `PolicyEngine` and `ActionGate` (`core/policies/`) are plain
deterministic Python — no LangGraph, no LLM calls, no framework
dependency. A controller (LLM-backed or not) may only *propose* a
`RetrievalAction`; the Policy Kernel decides ALLOW/REJECT/STOP/ESCALATE,
and only the Action Gate may authorize execution against the retrieval
fabric.

`core/policies/__init__.py` is currently a placeholder docstring stating
this constraint explicitly, so the boundary is documented before Phase 5
code lands, not retrofitted after a LangGraph-coupled implementation
already exists.

## Why

This is PRINCIPLE 1 and the CONTROL-PLANE BOUNDARY in method.txt: the LLM
must not control the system, and controllers never call tools directly.
Embedding policy logic inside LangGraph nodes would make it untestable in
isolation and would blur the boundary the skill treats as non-negotiable.

## Consequences

- Policy/ActionGate unit tests (Phase 5) will not need a LangGraph runtime
  at all — pure function/class tests against typed Pydantic inputs.
- When LangGraph is added, its nodes call into `core/policies/` as a
  library, never the other way around.
