
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class OutcomeStatus(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    PARTIAL_SUCCESS = "partial_success"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Outcome:
    """
    Represents the evaluated outcome of an experience.

    An outcome is an assessment of the complete execution,
    kept separate from execution events.
    """

    experience_id: str
    status: OutcomeStatus

    evaluated_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    summary: str | None = None

    def __post_init__(self) -> None:
        if not self.experience_id.strip():
            raise ValueError("experience_id must not be empty")

        if not isinstance(self.status, OutcomeStatus):
            raise ValueError("status must be an OutcomeStatus")

        if (
            not isinstance(self.evaluated_at, datetime)
            or self.evaluated_at.tzinfo is None
            or self.evaluated_at.utcoffset() is None
        ):
            raise ValueError("evaluated_at must be timezone-aware")
