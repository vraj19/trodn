
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping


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

    Kept separate from execution events because an outcome
    is an assessment of the complete execution.
    """

    experience_id: str

    status: OutcomeStatus = OutcomeStatus.UNKNOWN

    summary: str | None = None

    evaluated_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    evaluator: str | None = None

    evidence_event_ids: tuple[str, ...] = ()

    metrics: Mapping[str, float] = field(default_factory=dict)

    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.experience_id.strip():
            raise ValueError("experience_id must not be empty")

        if (
            not isinstance(self.evaluated_at, datetime)
            or self.evaluated_at.tzinfo is None
            or self.evaluated_at.utcoffset() is None
        ):
            raise ValueError("evaluated_at must be timezone-aware")

        object.__setattr__(
            self,
            "evidence_event_ids",
            tuple(self.evidence_event_ids),
        )

        object.__setattr__(
            self,
            "metrics",
            MappingProxyType(dict(self.metrics)),
        )

        object.__setattr__(
            self,
            "metadata",
            MappingProxyType(dict(self.metadata)),
        )
