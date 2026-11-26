from trodn_core.procedures.models import (
    Procedure,
    ProcedureVersion,
)


def build_procedure_text(
    procedure: Procedure,
    version: ProcedureVersion,
) -> str:
    """Build searchable text representing a procedure version."""

    return " ".join(
        (
            procedure.name,
            procedure.description,
            *version.applicability,
            *version.preconditions,
            *version.expected_outcomes,
            *version.constraints,
            *version.warnings,
            *(step.instruction for step in version.steps),
            *(step.condition or "" for step in version.steps),
            *(step.expected_result or "" for step in version.steps),
        )
    )