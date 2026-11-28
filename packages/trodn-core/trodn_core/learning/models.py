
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
    SKIPPED = "skipped"
    FAILED = "failed"

class LearningAction(str, Enum):
    SKIP = "skip"
    DIAGNOSE_WITH_LLM = "diagnose_with_llm"
    EXTRACT = "extract"


@dataclass(frozen=True, slots=True)
class LearningDecision:
    """Policy decision for one experience."""

    experience_id: str
    action: LearningAction
    allow_llm: bool = False
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.experience_id, str) or not self.experience_id.strip():
            raise ValueError("experience_id must not be empty")

        if not isinstance(self.action, LearningAction):
            raise ValueError("action must be a LearningAction")

        if not isinstance(self.allow_llm, bool):
            raise ValueError("allow_llm must be a boolean")

        reasons = tuple(self.reasons)

        if any(
            not isinstance(reason, str) or not reason.strip()
            for reason in reasons
        ):
            raise ValueError("reasons must contain non-empty strings")

        if self.action != LearningAction.DIAGNOSE_WITH_LLM and self.allow_llm:
            raise ValueError(
                "allow_llm can only be true for DIAGNOSE_WITH_LLM"
            )

        if self.action == LearningAction.DIAGNOSE_WITH_LLM and not self.allow_llm:
            raise ValueError(
                "DIAGNOSE_WITH_LLM requires allow_llm=True"
            )

        object.__setattr__(self, "reasons", reasons)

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
