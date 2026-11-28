
from dataclasses import FrozenInstanceError

import pytest

from trodn_core.procedures import (
    Procedure,
    deprecate,
    mark_validated,
    return_to_draft,
    start_validation,
    update_current_version,
)
from trodn_core.procedures.models import (
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)

pytestmark = pytest.mark.procedures

def create_procedure():
    return Procedure(
        name="API Rate Limit Handling",
        description="Handle API rate limits safely.",
    )


def create_version(
    procedure_id,
    version=1,
    status=ProcedureVersionStatus.DRAFT,
):
    return ProcedureVersion(
        procedure_id=procedure_id,
        version=version,
        steps=(
            ProcedureStep(
                instruction="Apply exponential backoff"
            ),
        ),
        status=status,
    )


def test_start_validation():
    version = create_version("procedure-123")

    updated = start_validation(version)

    assert updated.status == ProcedureVersionStatus.UNDER_VALIDATION
    assert version.status == ProcedureVersionStatus.DRAFT


def test_start_validation_rejects_non_draft():
    version = create_version(
        "procedure-123",
        status=ProcedureVersionStatus.VALIDATED,
    )

    with pytest.raises(ValueError, match="Only draft"):
        start_validation(version)


def test_mark_validated():
    version = create_version(
        "procedure-123",
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )

    updated = mark_validated(version)

    assert updated.status == ProcedureVersionStatus.VALIDATED


def test_mark_validated_rejects_non_validating_version():
    version = create_version("procedure-123")

    with pytest.raises(ValueError, match="Only versions under validation"):
        mark_validated(version)


def test_return_to_draft():
    version = create_version(
        "procedure-123",
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )

    updated = return_to_draft(version)

    assert updated.status == ProcedureVersionStatus.DRAFT


def test_return_to_draft_rejects_non_validating_version():
    version = create_version("procedure-123")

    with pytest.raises(ValueError, match="Only versions under validation"):
        return_to_draft(version)


def test_deprecate_validated_version():
    version = create_version(
        "procedure-123",
        status=ProcedureVersionStatus.VALIDATED,
    )

    updated = deprecate(version)

    assert updated.status == ProcedureVersionStatus.DEPRECATED


def test_deprecate_rejects_already_deprecated_version():
    version = create_version(
        "procedure-123",
        status=ProcedureVersionStatus.DEPRECATED,
    )

    with pytest.raises(ValueError, match="already deprecated"):
        deprecate(version)


def test_update_current_version():
    procedure = Procedure(
        id="procedure-1",
        name="Test procedure",
        description="Test description",
        current_version=0,
    )

    version = ProcedureVersion(
        id="version-1",
        procedure_id=procedure.id,
        version=1,
        steps=(ProcedureStep(instruction="Execute the task"),),
        status=ProcedureVersionStatus.VALIDATED,
    )

    updated = update_current_version(procedure, version)

    assert updated.current_version == 1
    assert procedure.current_version == 0


def test_update_current_version_rejects_unvalidated_version():
    procedure = create_procedure()
    version = create_version(procedure.id, version=2)

    with pytest.raises(ValueError, match="Only validated"):
        update_current_version(procedure, version)


def test_update_current_version_rejects_different_procedure():
    procedure = create_procedure()
    version = create_version(
        "another-procedure",
        version=2,
        status=ProcedureVersionStatus.VALIDATED,
    )

    with pytest.raises(ValueError, match="does not belong"):
        update_current_version(procedure, version)


def test_lifecycle_operations_preserve_immutability():
    version = create_version("procedure-123")

    updated = start_validation(version)

    with pytest.raises(FrozenInstanceError):
        version.status = ProcedureVersionStatus.VALIDATED

    assert updated.status == ProcedureVersionStatus.UNDER_VALIDATION


def test_new_version_does_not_deprecate_old_version():
    procedure = create_procedure()

    v1 = create_version(
        procedure.id,
        version=1,
        status=ProcedureVersionStatus.VALIDATED,
    )

    v2 = create_version(
        procedure.id,
        version=2,
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )

    validated_v2 = mark_validated(v2)

    assert v1.status == ProcedureVersionStatus.VALIDATED
    assert validated_v2.status == ProcedureVersionStatus.VALIDATED
