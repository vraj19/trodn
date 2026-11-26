
import pytest

from trodn_core.experience import (
    Experience,
    ExecutionEvent,
    EventType,
    Outcome,
    OutcomeStatus,
)

from trodn_core.diagnosis import (
    Diagnosis,
    Finding,
    FindingType,
    FindingSource,
)

pytestmark = pytest.mark.diagnosis

def test_finding_creation():
    finding = Finding(
        finding_type=FindingType.SUCCESS,
        description="Token validation resolved the authentication issue",
        evidence_event_ids=("event-1",),
        confidence=0.95,
    )

    assert finding.finding_type == FindingType.SUCCESS
    assert finding.confidence == 0.95
    assert finding.evidence_event_ids == ("event-1",)


def test_finding_supports_inferred_source():
    finding = Finding(
        finding_type=FindingType.INEFFICIENCY,
        description="The agent likely repeated an unnecessary API call",
        source=FindingSource.INFERRED,
        confidence=0.8,
    )

    assert finding.source == FindingSource.INFERRED


@pytest.mark.parametrize(
    "confidence",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.1,
        1.1,
    ],
)

def test_finding_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        Finding(
            finding_type=FindingType.FAILURE,
            description="Test finding",
            confidence=confidence,
        )

@pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
def test_finding_accepts_valid_confidence(confidence):
    finding = Finding(
        finding_type=FindingType.SUCCESS,
        description="Test finding",
        confidence=confidence,
    )

    assert finding.confidence == confidence

def test_finding_rejects_empty_description():
    with pytest.raises(ValueError):
        Finding(
            finding_type=FindingType.FAILURE,
            description=" ",
        )


def test_diagnosis_creation():
    diagnosis = Diagnosis(
        experience_id="exp-1",
        summary="Agent resolved the task successfully",
        findings=(
            Finding(
                finding_type=FindingType.SUCCESS,
                description="Token refresh resolved the issue",
            ),
        ),
        evaluator="test-evaluator",
    )

    assert diagnosis.experience_id == "exp-1"
    assert len(diagnosis.findings) == 1


def test_diagnosis_rejects_empty_experience_id():
    with pytest.raises(ValueError):
        Diagnosis(experience_id="")

import pytest

@pytest.mark.parametrize(
    "confidence",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.1,
        1.1,
    ],
)
def test_finding_rejects_invalid_confidence(confidence):
    with pytest.raises(ValueError):
        Finding(
            finding_type=FindingType.FAILURE,
            description="Test finding",
            confidence=confidence,
        )


@pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
def test_finding_accepts_valid_confidence(confidence):
    finding = Finding(
        finding_type=FindingType.SUCCESS,
        description="Test finding",
        confidence=confidence,
    )

    assert finding.confidence == confidence
