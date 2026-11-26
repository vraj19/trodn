import pytest

from trodn_core.experience import Outcome, OutcomeStatus


pytestmark = pytest.mark.experience


def test_successful_outcome():
    outcome = Outcome(
        experience_id="experience-1",
        status=OutcomeStatus.SUCCESS,
        summary="Task completed",
    )

    assert outcome.experience_id == "experience-1"
    assert outcome.status == OutcomeStatus.SUCCESS


def test_partial_success_outcome():
    outcome = Outcome(
        experience_id="experience-2",
        status=OutcomeStatus.PARTIAL_SUCCESS,
        summary="Some subtasks failed",
        evidence_event_ids=("event-1", "event-2"),
    )

    assert outcome.status == OutcomeStatus.PARTIAL_SUCCESS
    assert len(outcome.evidence_event_ids) == 2


def test_outcome_metrics_are_immutable():
    outcome = Outcome(
        experience_id="experience-3",
        status=OutcomeStatus.SUCCESS,
        metrics={"successful_steps": 5.0},
    )

    with pytest.raises(TypeError):
        outcome.metrics["successful_steps"] = 10.0