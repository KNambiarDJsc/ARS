"""Generation-quality judging.

Interface only. Answer correctness and faithfulness need a judge, and the
only judge available before Phase 6's deterministic verifier is an LLM --
which would put non-determinism inside the measuring instrument. See ADR
007 for the full argument.
"""

from __future__ import annotations

from evaluation.generation.base import Judge, Judgement

__all__ = ["Judge", "Judgement"]
