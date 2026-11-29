
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ProcedureOrigin(str, Enum):
    AUTHORED = "authored"
    LEARNED = "learned"


class ProcedureVersionStatus(str, Enum):
    DRAFT = "draft"
    UNDER_VALIDATION = "under_validation"
    VALIDATED = "validated"
    DEPRECATED = "deprecated"


@dataclass(frozen=True, slots=True)
class ProcedureStep:
    """A semantic instruction within a reusable procedure."""

    instruction: str

    id: str = field(default_factory=lambda: str(uuid4()))

    condition: str | None = None
    expected_result: str | None = None

    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError("instruction must not be empty")

        if self.condition is not None and (
            not isinstance(self.condition, str) or not self.condition.strip()
        ):
            raise ValueError("condition must not be empty")

        if self.expected_result is not None and (
            not isinstance(self.expected_result, str)
            or not self.expected_result.strip()
        ):
            raise ValueError("expected_result must not be empty")

        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class Procedure:
    """Stable identity of a reusable agent strategy."""

    name: str
    description: str

    id: str = field(default_factory=lambda: str(uuid4()))

    origin: ProcedureOrigin = ProcedureOrigin.LEARNED

    # 0 means no validated version exists yet.
    current_version: int = 0

    created_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must not be empty")

        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("description must not be empty")

        if (
            isinstance(self.current_version, bool)
            or not isinstance(self.current_version, int)
            or self.current_version < 0
        ):
            raise ValueError("current_version must be an integer >= 0")

        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.tzinfo is None
            or self.created_at.utcoffset() is None
        ):
            raise ValueError("created_at must be timezone-aware")


@dataclass(frozen=True, slots=True)
class ProcedureVersion:
    """An immutable revision of a reusable procedure."""

    procedure_id: str
    version: int
    steps: tuple[ProcedureStep, ...]

    id: str = field(default_factory=lambda: str(uuid4()))

    status: ProcedureVersionStatus = ProcedureVersionStatus.DRAFT

    applicability: tuple[str, ...] = ()
    preconditions: tuple[str, ...] = ()
    expected_outcomes: tuple[str, ...] = ()

    constraints: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    source_finding_ids: tuple[str, ...] = ()
    source_experience_id: str | None = None

    created_at: datetime = field(default_factory=utc_now)

    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.procedure_id, str) or not self.procedure_id.strip():
            raise ValueError("procedure_id must not be empty")

        if (
            isinstance(self.version, bool)
            or not isinstance(self.version, int)
            or self.version < 1
        ):
            raise ValueError("version must be an integer >= 1")

        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.tzinfo is None
            or self.created_at.utcoffset() is None
        ):
            raise ValueError("created_at must be timezone-aware")

        steps = tuple(self.steps)

        if not steps:
            raise ValueError("A procedure must contain at least one step")

        if any(not isinstance(step, ProcedureStep) for step in steps):
            raise ValueError("steps must contain ProcedureStep instances")

        object.__setattr__(self, "steps", steps)

        for name in (
            "applicability",
            "preconditions",
            "expected_outcomes",
            "constraints",
            "warnings",
            "source_finding_ids",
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
