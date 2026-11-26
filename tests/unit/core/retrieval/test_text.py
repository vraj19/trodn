import pytest
from trodn_core.procedures.models import (
    Procedure,
    ProcedureStep,
    ProcedureVersion,
)
from trodn_core.retrieval.text import build_procedure_text

pytestmark = pytest.mark.retrieval



def test_build_procedure_text_includes_procedure_details():
    procedure = Procedure(
        id="procedure-1",
        name="Database Recovery",
        description="Recover a failed database.",
    )

    version = ProcedureVersion(
        procedure_id=procedure.id,
        version=1,
        steps=(
            ProcedureStep(instruction="Restore the database from backup."),
        ),
        applicability=("PostgreSQL",),
        preconditions=("Backup available",),
        expected_outcomes=("Database restored",),
        constraints=("Read-only backup",),
        warnings=("Avoid production writes",),
    )
    result = build_procedure_text(procedure, version)

    expected_terms = (
        "Database Recovery",
        "Recover a failed database",
        "PostgreSQL",
        "Backup available",
        "Database restored",
        "Read-only backup",
        "Avoid production writes",
    )

    for term in expected_terms:
        assert term in result


def test_build_procedure_text_includes_step_details():
    procedure = Procedure(
        name="Database Recovery",
        description="Recover a failed database",
    )

    version = ProcedureVersion(
        procedure_id=procedure.id,
        version=1,
        steps=(
            ProcedureStep(
                instruction="Restore the backup",
                condition="Backup verification passed",
                expected_result="Database is available",
            ),
        ),
    )

    result = build_procedure_text(procedure, version)

    assert "Restore the backup" in result
    assert "Backup verification passed" in result
    assert "Database is available" in result


def test_build_procedure_text_handles_optional_step_fields():
    procedure = Procedure(
        name="Simple Task",
        description="Execute a simple task",
    )

    version = ProcedureVersion(
        procedure_id=procedure.id,
        version=1,
        steps=(
            ProcedureStep(instruction="Execute task"),
        ),
    )

    result = build_procedure_text(procedure, version)

    assert "Execute task" in result
    assert result.strip()