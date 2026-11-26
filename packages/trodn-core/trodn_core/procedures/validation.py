
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome, OutcomeStatus
from trodn_core.experience.events import ExecutionEvent
from trodn_core.procedures.models import ProcedureVersion


class ValidationStatus(str, Enum):
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    VALIDATED = "validated"
    NEEDS_REFINEMENT = "needs_refinement"

@dataclass(frozen=True, slots=True)
class ValidationEvidence:
    """Execution evidence used to validate a procedure version."""

    experience: Experience
    outcome: Outcome
    events: tuple[ExecutionEvent, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "events", tuple(self.events))


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Assessment of a procedure version based on execution evidence."""

    procedure_version_id: str

    sample_size: int

    success_count: int
    failure_count: int
    partial_success_count: int
    unknown_count: int

    success_rate: float

    status: ValidationStatus

    summary: str | None = None
    
    def __post_init__(self) -> None:
        if not self.procedure_version_id.strip():
            raise ValueError("procedure_version_id must not be empty")

        counts = (
            self.sample_size,
            self.success_count,
            self.failure_count,
            self.partial_success_count,
            self.unknown_count,
        )

        if any(count < 0 for count in counts):
            raise ValueError("validation counts must not be negative")

        total = (
            self.success_count
            + self.failure_count
            + self.partial_success_count
            + self.unknown_count
        )

        if total != self.sample_size:
            raise ValueError("outcome counts must equal sample_size")

        if not 0.0 <= self.success_rate <= 1.0:
            raise ValueError("success_rate must be between 0 and 1")

class ProcedureValidator(ABC):
    """
    Defines the contract for validating procedure versions
    against execution evidence.
    """

    @abstractmethod
    def validate(
        self,
        procedure_version: ProcedureVersion,
        evidence: tuple[ValidationEvidence, ...],
    ) -> ValidationResult:
        """
        Evaluate a procedure version using execution evidence.

        Only executions that actually applied the target
        procedure version should be considered.
        """
        raise NotImplementedError


class DefaultProcedureValidator(ProcedureValidator):
    """
    Validates a procedure using accumulated execution outcomes.

    Only independent executions that applied the exact target
    procedure version are included in the evaluation.
    """

    def __init__(
        self,
        minimum_sample_size: int = 3,
        minimum_success_rate: float = 0.8,
    ) -> None:
        if (
            isinstance(minimum_sample_size, bool)
            or minimum_sample_size < 1
        ):
            raise ValueError("minimum_sample_size must be at least 1")

        if not 0.0 <= minimum_success_rate <= 1.0:
            raise ValueError(
                "minimum_success_rate must be between 0 and 1"
            )

        self.minimum_sample_size = minimum_sample_size
        self.minimum_success_rate = minimum_success_rate

    def validate(
        self,
        procedure_version: ProcedureVersion,
        evidence: tuple[ValidationEvidence, ...],
    ) -> ValidationResult:
        # Keep one valid evidence record per independent experience.
        relevant: dict[str, ValidationEvidence] = {}

        for item in evidence:
            experience_id = item.experience.id

            if experience_id in relevant:
                continue

            # The outcome must belong to the same execution.
            if item.outcome.experience_id != experience_id:
                continue

            if any(
                event.experience_id != experience_id
                for event in item.events
            ):
                continue

            applied = any(
                event.name == "procedure_applied"
                and event.experience_id == experience_id
                and event.input.get("procedure_version_id")
                == procedure_version.id
                for event in item.events
            )

            if applied:
                relevant[experience_id] = item

        outcomes = tuple(relevant.values())

        success_count = sum(
            item.outcome.status == OutcomeStatus.SUCCESS
            for item in outcomes
        )
        failure_count = sum(
            item.outcome.status == OutcomeStatus.FAILURE
            for item in outcomes
        )
        partial_success_count = sum(
            item.outcome.status == OutcomeStatus.PARTIAL_SUCCESS
            for item in outcomes
        )
        unknown_count = sum(
            item.outcome.status in (
                OutcomeStatus.UNKNOWN,
                OutcomeStatus.CANCELLED,
            )
            for item in outcomes
        )

        sample_size = len(outcomes)
        success_rate = (
            success_count / sample_size
            if sample_size
            else 0.0
        )

        if sample_size < self.minimum_sample_size:
            status = ValidationStatus.INSUFFICIENT_EVIDENCE
            summary = (
                f"Insufficient evidence: {sample_size} independent "
                f"executions; {self.minimum_sample_size} required."
            )
        elif success_rate >= self.minimum_success_rate:
            status = ValidationStatus.VALIDATED
            summary = (
                f"Validated with a {success_rate:.1%} success rate "
                f"across {sample_size} independent executions."
            )
        else:
            status = ValidationStatus.NEEDS_REFINEMENT
            summary = (
                f"Success rate of {success_rate:.1%} across "
                f"{sample_size} independent executions is below "
                f"the required {self.minimum_success_rate:.1%}."
            )

        return ValidationResult(
            procedure_version_id=procedure_version.id,
            sample_size=sample_size,
            success_count=success_count,
            failure_count=failure_count,
            partial_success_count=partial_success_count,
            unknown_count=unknown_count,
            success_rate=success_rate,
            status=status,
            summary=summary,
        )