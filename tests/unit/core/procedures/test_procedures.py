
from dataclasses import FrozenInstanceError
from datetime import timezone

import pytest

from trodn_core.procedures import Procedure
from trodn_core.procedures.models import (
    ProcedureOrigin,
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)

pytestmark = pytest.mark.procedures


def test_procedure_step_creation():
    step = ProcedureStep(
        instruction="Inspect the API response",
        condition="HTTP 429 received",
        expected_result="Rate-limit headers identified",
    )

    assert step.instruction == "Inspect the API response"
    assert step.condition == "HTTP 429 received"
    assert step.expected_result == "Rate-limit headers identified"
    assert step.id


def test_procedure_step_requires_instruction():
    with pytest.raises(ValueError, match="instruction"):
        ProcedureStep(instruction="  ")


def test_procedure_step_rejects_empty_condition():
    with pytest.raises(ValueError, match="condition"):
        ProcedureStep(
            instruction="Inspect response",
            condition=" ",
        )


def test_procedure_step_rejects_empty_expected_result():
    with pytest.raises(ValueError, match="expected_result"):
        ProcedureStep(
            instruction="Inspect response",
            expected_result=" ",
        )


def test_procedure_step_copies_metadata():
    metadata = {"category": "api"}

    step = ProcedureStep(
        instruction="Inspect response",
        metadata=metadata,
    )

    metadata["category"] = "database"

    assert step.metadata["category"] == "api"


def test_procedure_step_is_frozen():
    step = ProcedureStep(instruction="Inspect response")

    with pytest.raises(FrozenInstanceError):
        step.instruction = "Different instruction"


def test_procedure_creation():
    procedure = Procedure(
        name="API Rate Limit Handling",
        description="Handle API rate limits safely.",
    )

    assert procedure.name == "API Rate Limit Handling"
    assert procedure.description == "Handle API rate limits safely."
    assert procedure.id
    assert procedure.origin == ProcedureOrigin.LEARNED
    assert procedure.current_version == 0


def test_authored_procedure():
    procedure = Procedure(
        name="API Retry Policy",
        description="Standard retry policy.",
        origin=ProcedureOrigin.AUTHORED,
    )

    assert procedure.origin == ProcedureOrigin.AUTHORED


def test_procedure_has_utc_creation_timestamp():
    procedure = Procedure(
        name="Retry Policy",
        description="Handle retries.",
    )

    assert procedure.created_at.tzinfo == timezone.utc


def test_procedure_is_frozen():
    procedure = Procedure(
        name="Retry Policy",
        description="Handle retries.",
    )

    with pytest.raises(FrozenInstanceError):
        procedure.name = "Another procedure"


@pytest.mark.parametrize("name", ["", " ", "\t"])
def test_procedure_rejects_empty_name(name):
    with pytest.raises(ValueError, match="name"):
        Procedure(
            name=name,
            description="Test description.",
        )


@pytest.mark.parametrize("description", ["", " ", "\t"])
def test_procedure_rejects_empty_description(description):
    with pytest.raises(ValueError, match="description"):
        Procedure(
            name="Test procedure",
            description=description,
        )


@pytest.mark.parametrize(
    "current_version",
    [-1, 1.5, True, "1", None],
)
def test_procedure_rejects_invalid_current_version(current_version):
    with pytest.raises(ValueError, match="current_version"):
        Procedure(
            name="Test procedure",
            description="Test description",
            current_version=current_version,
        )

def test_procedure_version_creation():
    step = ProcedureStep(
        instruction="Apply exponential backoff"
    )

    version = ProcedureVersion(
        procedure_id="procedure-123",
        version=1,
        steps=(step,),
    )

    assert version.procedure_id == "procedure-123"
    assert version.version == 1
    assert version.steps == (step,)
    assert version.status == ProcedureVersionStatus.DRAFT
    assert version.id


def test_procedure_version_supports_authored_procedures():
    step = ProcedureStep(instruction="Inspect API response")

    version = ProcedureVersion(
        procedure_id="procedure-123",
        version=1,
        steps=(step,),
    )

    # Authored procedures do not require execution findings.
    assert version.source_finding_ids == ()


def test_procedure_version_rejects_empty_procedure_id():
    with pytest.raises(ValueError, match="procedure_id"):
        ProcedureVersion(
            procedure_id=" ",
            version=1,
            steps=(ProcedureStep(instruction="Inspect"),),
        )


@pytest.mark.parametrize(
    "version_number",
    [0, -1, True, 1.5],
)
def test_procedure_version_rejects_invalid_version(version_number):
    with pytest.raises(ValueError, match="version"):
        ProcedureVersion(
            procedure_id="procedure-123",
            version=version_number,
            steps=(ProcedureStep(instruction="Inspect"),),
        )


def test_procedure_version_requires_steps():
    with pytest.raises(ValueError, match="at least one step"):
        ProcedureVersion(
            procedure_id="procedure-123",
            version=1,
            steps=(),
        )


def test_procedure_version_rejects_invalid_step_type():
    with pytest.raises(ValueError, match="ProcedureStep"):
        ProcedureVersion(
            procedure_id="procedure-123",
            version=1,
            steps=("not a procedure step",),
        )


def test_procedure_version_normalizes_collections():
    step = ProcedureStep(instruction="Inspect API response")

    version = ProcedureVersion(
        procedure_id="procedure-123",
        version=1,
        steps=[step],
        applicability=["HTTP APIs"],
        preconditions=["HTTP 429 received"],
        expected_outcomes=["Request succeeds"],
        warnings=["Do not retry indefinitely"],
    )

    assert isinstance(version.steps, tuple)
    assert isinstance(version.applicability, tuple)
    assert isinstance(version.preconditions, tuple)
    assert isinstance(version.expected_outcomes, tuple)
    assert isinstance(version.warnings, tuple)


def test_procedure_version_rejects_empty_collection_values():
    with pytest.raises(ValueError, match="applicability"):
        ProcedureVersion(
            procedure_id="procedure-123",
            version=1,
            steps=(ProcedureStep(instruction="Inspect"),),
            applicability=(" ",),
        )


def test_procedure_version_supports_source_findings():
    version = ProcedureVersion(
        procedure_id="procedure-123",
        version=1,
        steps=(ProcedureStep(instruction="Apply retry"),),
        source_finding_ids=("finding-1", "finding-2"),
    )

    assert version.source_finding_ids == (
        "finding-1",
        "finding-2",
    )


def test_procedure_version_has_utc_timestamp():
    version = ProcedureVersion(
        procedure_id="procedure-123",
        version=1,
        steps=(ProcedureStep(instruction="Inspect"),),
    )

    assert version.created_at.tzinfo == timezone.utc


def test_procedure_version_is_frozen():
    version = ProcedureVersion(
        procedure_id="procedure-123",
        version=1,
        steps=(ProcedureStep(instruction="Inspect"),),
    )

    with pytest.raises(FrozenInstanceError):
        version.version = 2


def test_procedure_defaults_to_no_validated_version():
    procedure = Procedure(
        name="Retry failed tool call",
        description="Retry a failed tool call with a bounded backoff.",
    )

    assert procedure.current_version == 0


def test_procedure_allows_zero_current_version():
    procedure = Procedure(
        name="Retry failed tool call",
        description="Retry a failed tool call with a bounded backoff.",
        current_version=0,
    )

    assert procedure.current_version == 0


def test_procedure_rejects_negative_current_version():
    with pytest.raises(
        ValueError,
        match="current_version must be an integer >= 0",
    ):
        Procedure(
            name="Retry failed tool call",
            description="Retry a failed tool call.",
            current_version=-1,
        )


def test_procedure_rejects_boolean_current_version():
    with pytest.raises(
        ValueError,
        match="current_version must be an integer >= 0",
    ):
        Procedure(
            name="Retry failed tool call",
            description="Retry a failed tool call.",
            current_version=True,
        )

def test_procedure_allows_zero_current_version():
    procedure = Procedure(
        name="Test procedure",
        description="Test description",
        current_version=0,
    )

    assert procedure.current_version == 0
