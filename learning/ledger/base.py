"""TrajectoryStore interface — the Layer-1 learning ledger.

Append-only. A trajectory is written once, when the request finishes, and
is never edited afterwards; later knowledge about that request arrives as
`FeedbackEvent`s pointing at the same `trace_id`. That split is what keeps
the ledger usable as a training set: the record of what the system did
stays fixed even as our opinion of whether it was right changes.

Writing a trajectory must never be able to fail a user's request — an
implementation that cannot persist should drop the record and emit a
metric, not raise into the request path.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from datetime import datetime

from core.schemas.learning import FeedbackEvent, LearningTrajectory


class TrajectoryStore(ABC):
    @abstractmethod
    async def append(self, trajectory: LearningTrajectory) -> None:
        """Persist one finished request. Must not raise into the request path."""

    @abstractmethod
    async def append_feedback(self, feedback: FeedbackEvent) -> None:
        """Attach a later-arriving signal to an already-written trajectory."""

    @abstractmethod
    async def get(self, trace_id: str, tenant_id: str) -> LearningTrajectory | None:
        """Fetch one trajectory. `tenant_id` is required, not optional —
        trajectories are tenant-scoped data like any other."""

    @abstractmethod
    def iter_trajectories(
        self,
        tenant_id: str,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> AsyncIterator[LearningTrajectory]:
        """Stream trajectories for offline training/evaluation.

        Streamed rather than returned as a list: training sets are expected
        to outgrow memory long before they outgrow usefulness.
        """

    @abstractmethod
    def iter_feedback(self, trace_id: str, tenant_id: str) -> AsyncIterator[FeedbackEvent]:
        """Stream every signal recorded against one request."""
