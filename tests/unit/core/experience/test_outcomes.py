
import pytest
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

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
    assert outcome.summary == "Task completed"
    assert isinstance(outcome.evaluated_at, datetime)
    assert outcome.evaluated_at.tzinfo == timezone.utc


def test_partial_success_outcome():
    outcome = Outcome(
        experience_id="experience-2",
        status=OutcomeStatus.PARTIAL_SUCCESS,
        summary="Some subtasks failed",
    )

    assert outcome.status == OutcomeStatus.PARTIAL_SUCCESS
    assert outcome.summary == "Some subtasks failed"


def test_outcome_requires_status():
    with pytest.raises(TypeError):
        Outcome(experience_id="experience-3")


def test_outcome_rejects_empty_experience_id():
    with pytest.raises(ValueError, match="experience_id"):
        Outcome(
            experience_id=" ",
            status=OutcomeStatus.SUCCESS,
        )


def test_outcome_rejects_invalid_status():
    with pytest.raises(ValueError, match="status"):
        Outcome(
            experience_id="experience-4",
            status="success",
        )


def test_outcome_rejects_naive_evaluated_at():
    with pytest.raises(ValueError, match="timezone-aware"):
        Outcome(
            experience_id="experience-5",
            status=OutcomeStatus.SUCCESS,
            evaluated_at=datetime(2026, 1, 1),
        )


def test_outcome_is_immutable():
    outcome = Outcome(
        experience_id="experience-6",
        status=OutcomeStatus.SUCCESS,
    )

    with pytest.raises(FrozenInstanceError):
        outcome.status = OutcomeStatus.FAILURE
