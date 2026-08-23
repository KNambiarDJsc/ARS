"""LabelExtractor interface — trajectory + feedback -> training labels.

This is where weak and strong signals get combined, and it is the only
place allowed to decide a label's `SignalStrength`. Implementations must
respect the rule `TrainingLabel` enforces: an interaction signal on its own
(a click, a dwell) never produces a STRONG label — it needs a correction,
a human review, a verifier result, or a workflow outcome behind it.

Extraction is pure: same trajectory + same feedback + same
`dataset_version` must always yield the same labels, so a training set can
be rebuilt from the ledger rather than archived alongside it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from core.schemas.enums import LearnedPolicyType
from core.schemas.learning import FeedbackEvent, LearningTrajectory, TrainingLabel


class LabelExtractor(ABC):
    policy_type: LearnedPolicyType

    @abstractmethod
    def extract(
        self,
        trajectory: LearningTrajectory,
        feedback: Sequence[FeedbackEvent],
        dataset_version: str,
    ) -> tuple[TrainingLabel, ...]:
        """Derive labels for `policy_type` from one request's record.

        Return an empty tuple when the trajectory carries no usable signal
        — silence is a valid answer and is far better than a fabricated
        label.
        """
