"""Bounded agentic layer.

Phase 1 ships `agents.baseline` (a straight-line pipeline) and
`agents.generation` (BOUNDARY 7). The planner, analyzer, verifier, and the
Fast/Adaptive/Deep controllers land in Phases 4-7, each gated by the Policy
Engine and Action Gate rather than free to act on a model's say-so.
"""
