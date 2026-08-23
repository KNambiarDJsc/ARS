"""PolicyRegistry interface — the versioned home of every learned artifact.

The registry is the *only* way a learned policy reaches the request path.
Controllers resolve the active policy for a target by asking the registry;
they never load a model file, and they always have a deterministic baseline
to fall back to when the registry returns nothing.

Registry entries are immutable. `promote` and `rollback` move a pointer
between existing `policy_id`s — they never edit an artifact in place, which
is what makes a rollback instant and auditable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.schemas.enums import LearnedPolicyStatus, LearnedPolicyType
from core.schemas.learning import LearnedPolicy, PromotionReport


class PolicyRegistry(ABC):
    @abstractmethod
    async def register(self, policy: LearnedPolicy) -> None:
        """Store a new artifact. Re-registering an existing `policy_id` with
        different content is an error, not an update."""

    @abstractmethod
    async def get(self, policy_id: str) -> LearnedPolicy | None: ...

    @abstractmethod
    async def get_active(
        self, policy_type: LearnedPolicyType, tenant_id: str
    ) -> LearnedPolicy | None:
        """The artifact currently serving this target for this tenant.

        Returning `None` is normal and means "use the deterministic
        baseline" — every caller must handle it without degrading.
        """

    @abstractmethod
    async def list_by_status(
        self, policy_type: LearnedPolicyType, status: LearnedPolicyStatus
    ) -> tuple[LearnedPolicy, ...]:
        """Used to find what is currently shadowing or canarying a target."""

    @abstractmethod
    async def promote(self, policy_id: str, report: PromotionReport) -> LearnedPolicy:
        """Advance a policy's status, given a passing gate report.

        Implementations must refuse a `report` whose `approved` is False,
        whose `policy_id` does not match, or whose `from_status` does not
        match the registry's current state.
        """

    @abstractmethod
    async def rollback(self, policy_type: LearnedPolicyType, tenant_id: str, reason: str) -> None:
        """Return this target to its previous known-good artifact, or to the
        deterministic baseline if there is none. Must be safe to call from
        an automated health check."""
