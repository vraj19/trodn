
from dataclasses import FrozenInstanceError

import pytest

from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome, OutcomeStatus
from trodn_core.experience.events import ExecutionEvent, EventType
from trodn_core.procedures import ProcedureValidator
from trodn_core.procedures.models import (
    ProcedureStep,
    ProcedureVersion,
)
from trodn_core.procedures.validation import (
    DefaultProcedureValidator,
    ValidationEvidence,
    ValidationResult,
    ValidationStatus,
)


pytestmark = pytest.mark.procedures


def create_procedure_version():
    return ProcedureVersion(
        procedure_id="procedure-123",
        version=1,
        steps=(
            ProcedureStep(
                instruction="Apply exponential backoff"
            ),
        ),
    )


def create_evidence(
    procedure_version_id: str,
    status: OutcomeStatus,
) -> ValidationEvidence:
    experience = Experience(
        agent_id="agent-1",
        task="Handle API rate limit",
    )

    outcome = Outcome(
        experience_id=experience.id,
        status=status,
    )

    event = ExecutionEvent(
        experience_id=experience.id,
        agent_id=experience.agent_id,
        sequence_number=0,
        event_type=EventType.ACTION,
        name="procedure_applied",
        input={
            "procedure_id": "procedure-123",
            "procedure_version_id": procedure_version_id,
        },
    )

    return ValidationEvidence(
        experience=experience,
        outcome=outcome,
        events=(event,),
    )


def test_validator_counts_execution_outcomes():
    validator = DefaultProcedureValidator()
    version = create_procedure_version()

    evidence = (
        create_evidence(version.id, OutcomeStatus.SUCCESS),
        create_evidence(version.id, OutcomeStatus.SUCCESS),
        create_evidence(version.id, OutcomeStatus.FAILURE),
        create_evidence(version.id, OutcomeStatus.PARTIAL_SUCCESS),
        create_evidence(version.id, OutcomeStatus.UNKNOWN),
    )

    result = validator.validate(version, evidence)

    assert result.sample_size == 5
    assert result.success_count == 2
    assert result.failure_count == 1
    assert result.partial_success_count == 1
    assert result.unknown_count == 1
    assert result.success_rate == 0.4
    assert result.status == ValidationStatus.NEEDS_REFINEMENT


def test_validator_validates_with_sufficient_successful_evidence():
    validator = DefaultProcedureValidator()
    version = create_procedure_version()

    evidence = (
        create_evidence(version.id, OutcomeStatus.SUCCESS),
        create_evidence(version.id, OutcomeStatus.SUCCESS),
        create_evidence(version.id, OutcomeStatus.SUCCESS),
        create_evidence(version.id, OutcomeStatus.SUCCESS),
        create_evidence(version.id, OutcomeStatus.FAILURE),
    )

    result = validator.validate(version, evidence)

    assert result.sample_size == 5
    assert result.success_rate == 0.8
    assert result.status == ValidationStatus.VALIDATED


def test_validator_ignores_other_procedure_versions():
    validator = DefaultProcedureValidator()
    version = create_procedure_version()

    evidence = (
        create_evidence(version.id, OutcomeStatus.SUCCESS),
        create_evidence("another-version", OutcomeStatus.FAILURE),
    )

    result = validator.validate(version, evidence)

    assert result.sample_size == 1
    assert result.success_count == 1
    assert result.failure_count == 0
    assert result.status == ValidationStatus.INSUFFICIENT_EVIDENCE


def test_validator_handles_empty_evidence():
    validator = DefaultProcedureValidator()
    version = create_procedure_version()

    result = validator.validate(version, ())

    assert result.sample_size == 0
    assert result.success_count == 0
    assert result.success_rate == 0.0
    assert result.status == ValidationStatus.INSUFFICIENT_EVIDENCE


def test_validator_rejects_duplicate_experiences():
    validator = DefaultProcedureValidator()
    version = create_procedure_version()

    item = create_evidence(version.id, OutcomeStatus.SUCCESS)

    result = validator.validate(version, (item, item, item))

    assert result.sample_size == 1
    assert result.success_count == 1
    assert result.status == ValidationStatus.INSUFFICIENT_EVIDENCE


def test_validator_counts_cancelled_as_unknown():
    validator = DefaultProcedureValidator()
    version = create_procedure_version()

    evidence = (
        create_evidence(version.id, OutcomeStatus.CANCELLED),
        create_evidence(version.id, OutcomeStatus.UNKNOWN),
        create_evidence(version.id, OutcomeStatus.SUCCESS),
    )

    result = validator.validate(version, evidence)

    assert result.sample_size == 3
    assert result.success_count == 1
    assert result.unknown_count == 2
    assert result.success_rate == pytest.approx(1 / 3)
    assert result.status == ValidationStatus.NEEDS_REFINEMENT


def test_validator_uses_configured_thresholds():
    validator = DefaultProcedureValidator(
        minimum_sample_size=2,
        minimum_success_rate=0.5,
    )
    version = create_procedure_version()

    evidence = (
        create_evidence(version.id, OutcomeStatus.SUCCESS),
        create_evidence(version.id, OutcomeStatus.FAILURE),
    )

    result = validator.validate(version, evidence)

    assert result.sample_size == 2
    assert result.success_rate == 0.5
    assert result.status == ValidationStatus.VALIDATED


def test_validator_requires_configured_minimum_sample_size():
    validator = DefaultProcedureValidator(
        minimum_sample_size=4,
        minimum_success_rate=0.5,
    )
    version = create_procedure_version()

    evidence = (
        create_evidence(version.id, OutcomeStatus.SUCCESS),
        create_evidence(version.id, OutcomeStatus.SUCCESS),
        create_evidence(version.id, OutcomeStatus.SUCCESS),
    )

    result = validator.validate(version, evidence)

    assert result.sample_size == 3
    assert result.status == ValidationStatus.INSUFFICIENT_EVIDENCE


@pytest.mark.parametrize("minimum_sample_size", [0, -1])
def test_validator_rejects_invalid_minimum_sample_size(
    minimum_sample_size,
):
    with pytest.raises(ValueError, match="minimum_sample_size"):
        DefaultProcedureValidator(
            minimum_sample_size=minimum_sample_size,
        )


@pytest.mark.parametrize("minimum_success_rate", [-0.1, 1.1])
def test_validator_rejects_invalid_success_rate_threshold(
    minimum_success_rate,
):
    with pytest.raises(ValueError, match="minimum_success_rate"):
        DefaultProcedureValidator(
            minimum_success_rate=minimum_success_rate,
        )


def test_validator_references_procedure_version():
    validator = DefaultProcedureValidator()
    version = create_procedure_version()

    result = validator.validate(
        version,
        (create_evidence(version.id, OutcomeStatus.SUCCESS),),
    )

    assert result.procedure_version_id == version.id

def test_validation_evidence_creation():
    evidence = create_evidence(
        "version-001",
        OutcomeStatus.SUCCESS,
    )

    assert isinstance(evidence.experience, Experience)
    assert isinstance(evidence.outcome, Outcome)
    assert len(evidence.events) == 1


def test_validation_evidence_normalizes_events():
    evidence = create_evidence(
        "version-001",
        OutcomeStatus.SUCCESS,
    )

    assert isinstance(evidence.events, tuple)


def test_validation_result_creation():
    result = ValidationResult(
        procedure_version_id="version-001",
        sample_size=5,
        success_count=4,
        failure_count=1,
        partial_success_count=0,
        unknown_count=0,
        success_rate=0.8,
        status=ValidationStatus.VALIDATED,
    )

    assert result.sample_size == 5
    assert result.success_rate == 0.8
    assert result.status == ValidationStatus.VALIDATED


def test_validation_result_is_frozen():
    result = ValidationResult(
        procedure_version_id="version-001",
        sample_size=1,
        success_count=1,
        failure_count=0,
        partial_success_count=0,
        unknown_count=0,
        success_rate=1.0,
        status=ValidationStatus.VALIDATED,
    )

    with pytest.raises(FrozenInstanceError):
        result.success_rate = 0.5


def test_validation_result_accepts_all_statuses():
    for status in ValidationStatus:
        result = ValidationResult(
            procedure_version_id="version-001",
            sample_size=1,
            success_count=1,
            failure_count=0,
            partial_success_count=0,
            unknown_count=0,
            success_rate=1.0,
            status=status,
        )

        assert result.status == status


def test_validation_result_rejects_empty_procedure_version_id():
    with pytest.raises(ValueError, match="procedure_version_id"):
        ValidationResult(
            procedure_version_id=" ",
            sample_size=0,
            success_count=0,
            failure_count=0,
            partial_success_count=0,
            unknown_count=0,
            success_rate=0.0,
            status=ValidationStatus.INSUFFICIENT_EVIDENCE,
        )


@pytest.mark.parametrize(
    "field",
    [
        "sample_size",
        "success_count",
        "failure_count",
        "partial_success_count",
        "unknown_count",
    ],
)
def test_validation_result_rejects_negative_counts(field):
    values = {
        "procedure_version_id": "version-001",
        "sample_size": 1,
        "success_count": 1,
        "failure_count": 0,
        "partial_success_count": 0,
        "unknown_count": 0,
        "success_rate": 1.0,
        "status": ValidationStatus.VALIDATED,
    }

    values[field] = -1

    with pytest.raises(ValueError, match="negative"):
        ValidationResult(**values)


def test_validation_result_rejects_inconsistent_counts():
    with pytest.raises(ValueError, match="sample_size"):
        ValidationResult(
            procedure_version_id="version-001",
            sample_size=5,
            success_count=4,
            failure_count=0,
            partial_success_count=0,
            unknown_count=0,
            success_rate=0.8,
            status=ValidationStatus.VALIDATED,
        )


@pytest.mark.parametrize("rate", [-0.1, 1.1])
def test_validation_result_rejects_invalid_success_rate(rate):
    with pytest.raises(ValueError, match="success_rate"):
        ValidationResult(
            procedure_version_id="version-001",
            sample_size=1,
            success_count=1,
            failure_count=0,
            partial_success_count=0,
            unknown_count=0,
            success_rate=rate,
            status=ValidationStatus.VALIDATED,
        )


def test_validation_result_accepts_zero_sample_size():
    result = ValidationResult(
        procedure_version_id="version-001",
        sample_size=0,
        success_count=0,
        failure_count=0,
        partial_success_count=0,
        unknown_count=0,
        success_rate=0.0,
        status=ValidationStatus.INSUFFICIENT_EVIDENCE,
    )

    assert result.sample_size == 0
    assert result.status == ValidationStatus.INSUFFICIENT_EVIDENCE


def test_validator_is_abstract():
    with pytest.raises(TypeError):
        ProcedureValidator()

