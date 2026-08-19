"""Policy/Action-Gate and controller-selection schemas.

`PolicyDecision` is produced by the deterministic Policy Kernel (never an
LLM) and is the only thing the Action Gate accepts as authorization input.
"""

from __future__ import annotations

from core.schemas.common import ARIPModel
from core.schemas.enums import ControllerType, PolicyDecisionType
from core.schemas.retrieval import RetrievalAction


class PolicyDecision(ARIPModel):
    decision: PolicyDecisionType
    reason: str
    action: RetrievalAction | None = None


class ControllerDecision(ARIPModel):
    controller: ControllerType
    reason: str
