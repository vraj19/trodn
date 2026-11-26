
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4


class LearningCycleStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"


class LearningTrigger(str, Enum):
    FINDING_THRESHOLD = "finding_threshold"
    SCHEDULED = "scheduled"
    MANUAL = "manual"
    RECURRING_FAILURE = "recurring_failure"


class LearningExperienceStatus(str, Enum):
    DISCOVERED = "discovered"
    PROCESSED = "processed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class LearningCycleMetrics:
    experiences_discovered: int = 0
    experiences_claimed: int = 0
    diagnoses_processed: int = 0
    findings_processed: int = 0
    procedures_extracted: int = 0
    procedures_matched: int = 0
    versions_validated: int = 0

    def __post_init__(self) -> None:
        for name in (
            "experiences_discovered",
            "experiences_claimed",
            "diagnoses_processed",
            "findings_processed",
            "procedures_extracted",
            "procedures_matched",
            "versions_validated",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")



@dataclass(frozen=True, slots=True)
class LearningCycle:
    id: str = field(default_factory=lambda: str(uuid4()))
    status: LearningCycleStatus = LearningCycleStatus.PENDING
    trigger: LearningTrigger = LearningTrigger.MANUAL

    started_at: datetime | None = None
    completed_at: datetime | None = None

    experience_ids: tuple[str, ...] = ()
    diagnosis_ids: tuple[str, ...] = ()
    candidate_procedure_ids: tuple[str, ...] = ()

    metrics: LearningCycleMetrics = field(
        default_factory=LearningCycleMetrics
    )

    scope_key: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:

        for name in ("started_at", "completed_at"):
            value = getattr(self, name)
            if value is not None and (
                value.tzinfo is None or value.utcoffset() is None
            ):
                raise ValueError(f"{name} must be timezone-aware")
        

        if not self.id.strip():
            raise ValueError("id must not be empty")

        if self.scope_key is not None and not self.scope_key.strip():
            raise ValueError("scope_key must not be empty")

        if (
            self.started_at is not None
            and self.completed_at is not None
            and self.completed_at < self.started_at
        ):
            raise ValueError(
                "completed_at cannot be earlier than started_at"
            )

        for name in (
            "experience_ids",
            "diagnosis_ids",
            "candidate_procedure_ids",
        ):
            values = tuple(getattr(self, name))

            if any(
                not isinstance(value, str) or not value.strip()
                for value in values
            ):
                raise ValueError(
                    f"{name} must contain non-empty strings"
                )

            object.__setattr__(self, name, values)

        object.__setattr__(self, "metadata", dict(self.metadata))
