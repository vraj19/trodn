from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from math import isfinite
from uuid import uuid4


class FindingType(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    INEFFICIENCY = "inefficiency"
    RISK = "risk"


class FindingSource(str, Enum):
    OBSERVED = "observed"
    INFERRED = "inferred"


@dataclass(frozen=True, slots=True)
class Finding:
    """An individual finding identified during diagnosis."""

    finding_type: FindingType
    description: str
    code: str

    id: str = field(default_factory=lambda: str(uuid4()))
    source: FindingSource = FindingSource.OBSERVED
    evidence_event_ids: tuple[str, ...] = ()
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.finding_type, FindingType):
            raise ValueError("finding_type must be a FindingType")

        if not isinstance(self.source, FindingSource):
            raise ValueError("source must be a FindingSource")

        if not self.description.strip():
            raise ValueError("Finding description must not be empty")

        if not self.code.strip():
            raise ValueError("Finding code must not be empty")

        if not isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                "Confidence must be a finite number between 0 and 1"
            )

        object.__setattr__(
            self,
            "evidence_event_ids",
            tuple(self.evidence_event_ids),
        )


@dataclass(frozen=True, slots=True)
class Diagnosis:
    """Analysis of an agent execution."""

    experience_id: str
    id: str = field(default_factory=lambda: str(uuid4()))
    summary: str = ""
    findings: tuple[Finding, ...] = ()
    evaluator: str | None = None
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.experience_id.strip():
            raise ValueError("experience_id must not be empty")

        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.tzinfo is None
            or self.created_at.utcoffset() is None
        ):
            raise ValueError("created_at must be timezone-aware")

        object.__setattr__(self, "findings", tuple(self.findings))
        object.__setattr__(self, "metadata", dict(self.metadata))