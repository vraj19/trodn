
from dataclasses import replace

from trodn_core.procedures.models import (
    Procedure,
    ProcedureVersion,
    ProcedureVersionStatus,
)


def start_validation(
    version: ProcedureVersion,
) -> ProcedureVersion:
    """Move a draft procedure version into validation."""

    if version.status != ProcedureVersionStatus.DRAFT:
        raise ValueError(
            "Only draft versions can enter validation"
        )

    return replace(
        version,
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )


def mark_validated(
    version: ProcedureVersion,
) -> ProcedureVersion:
    """Mark a successfully validated procedure version."""

    if version.status != ProcedureVersionStatus.UNDER_VALIDATION:
        raise ValueError(
            "Only versions under validation can be validated"
        )

    return replace(
        version,
        status=ProcedureVersionStatus.VALIDATED,
    )


def return_to_draft(
    version: ProcedureVersion,
) -> ProcedureVersion:
    """Return a failed candidate to draft for refinement."""

    if version.status != ProcedureVersionStatus.UNDER_VALIDATION:
        raise ValueError(
            "Only versions under validation can return to draft"
        )

    return replace(
        version,
        status=ProcedureVersionStatus.DRAFT,
    )


def deprecate(
    version: ProcedureVersion,
) -> ProcedureVersion:
    """Deprecate a procedure version."""

    if version.status == ProcedureVersionStatus.DEPRECATED:
        raise ValueError(
            "Version is already deprecated"
        )

    return replace(
        version,
        status=ProcedureVersionStatus.DEPRECATED,
    )


def update_current_version(
    procedure: Procedure,
    version: ProcedureVersion,
) -> Procedure:
    """
    Update the procedure's current version pointer.

    Only validated versions can become current.
    """

    if version.procedure_id != procedure.id:
        raise ValueError(
            "Version does not belong to this procedure"
        )

    if version.status != ProcedureVersionStatus.VALIDATED:
        raise ValueError(
            "Only validated versions can become current"
        )

    return replace(
        procedure,
        current_version=version.version,
    )
