
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import pytest

from trodn_core.learning.models import (
    LearningCycle,
    LearningCycleMetrics,
    LearningCycleStatus,
    LearningExperienceStatus,
    LearningTrigger,
)


pytestmark = pytest.mark.learning


def test_learning_cycle_creation():
    cycle = LearningCycle()

    assert cycle.id
    assert cycle.status == LearningCycleStatus.PENDING
    assert cycle.trigger == LearningTrigger.MANUAL
    assert cycle.completed_at is None


def test_learning_cycle_supports_different_triggers():
    cycle = LearningCycle(
        trigger=LearningTrigger.FINDING_THRESHOLD
    )

    assert cycle.trigger == LearningTrigger.FINDING_THRESHOLD


@pytest.mark.parametrize(
    "trigger",
    [
        LearningTrigger.FINDING_THRESHOLD,
        LearningTrigger.SCHEDULED,
        LearningTrigger.MANUAL,
        LearningTrigger.RECURRING_FAILURE,
    ],
)
def test_learning_cycle_accepts_all_triggers(trigger):
    cycle = LearningCycle(trigger=trigger)

    assert cycle.trigger == trigger


def test_learning_cycle_has_no_started_at_by_default():
    cycle = LearningCycle()

    assert cycle.status == LearningCycleStatus.PENDING
    assert cycle.started_at is None


def test_learning_cycle_rejects_invalid_completion_time():
    started_at = datetime.now(timezone.utc)

    with pytest.raises(
        ValueError,
        match="completed_at cannot be earlier",
    ):
        LearningCycle(
            started_at=started_at,
            completed_at=started_at - timedelta(seconds=1),
        )


@pytest.mark.parametrize(
    "field_name",
    ["started_at", "completed_at"],
)
def test_learning_cycle_rejects_naive_timestamps(field_name):
    with pytest.raises(
        ValueError,
        match=f"{field_name} must be timezone-aware",
    ):
        LearningCycle(
            **{field_name: datetime(2026, 1, 1)}
        )


def test_learning_cycle_normalizes_collections():
    cycle = LearningCycle(
        experience_ids=["experience-1", "experience-2"],
        diagnosis_ids=["diagnosis-1"],
        candidate_procedure_ids=["procedure-1"],
    )

    assert isinstance(cycle.experience_ids, tuple)
    assert isinstance(cycle.diagnosis_ids, tuple)
    assert isinstance(cycle.candidate_procedure_ids, tuple)


@pytest.mark.parametrize(
    "field_name",
    [
        "experience_ids",
        "diagnosis_ids",
        "candidate_procedure_ids",
    ],
)
def test_learning_cycle_rejects_empty_references(field_name):
    with pytest.raises(ValueError, match=field_name):
        LearningCycle(**{field_name: (" ",)})


def test_learning_cycle_rejects_empty_id():
    with pytest.raises(ValueError, match="id must not be empty"):
        LearningCycle(id=" ")


def test_learning_cycle_rejects_empty_scope_key():
    with pytest.raises(ValueError, match="scope_key must not be empty"):
        LearningCycle(scope_key=" ")


def test_learning_cycle_copies_metadata():
    metadata = {"source": "scheduled"}

    cycle = LearningCycle(metadata=metadata)

    metadata["source"] = "manual"

    assert cycle.metadata["source"] == "scheduled"


def test_learning_cycle_is_frozen():
    cycle = LearningCycle()

    with pytest.raises(FrozenInstanceError):
        cycle.status = LearningCycleStatus.RUNNING


def test_learning_cycle_supports_completed_status():
    cycle = LearningCycle(
        status=LearningCycleStatus.COMPLETED,
    )

    assert cycle.status == LearningCycleStatus.COMPLETED


def test_learning_cycle_can_have_no_candidates():
    cycle = LearningCycle(
        status=LearningCycleStatus.COMPLETED,
    )

    assert cycle.candidate_procedure_ids == ()


def test_partial_status_exists():
    assert LearningCycleStatus.PARTIAL.value == "partial"


def test_learning_metrics_defaults():
    metrics = LearningCycleMetrics()

    assert metrics.experiences_discovered == 0



def test_learning_metrics_rejects_negative_counts():
    with pytest.raises(ValueError, match="findings_processed"):
        LearningCycleMetrics(findings_processed=-1)



def test_learning_cycle_stores_scope():
    cycle = LearningCycle(scope_key="agent:research")

    assert cycle.scope_key == "agent:research"


def test_learning_cycle_can_update_metrics():
    cycle = LearningCycle()

    updated = replace(
        cycle,
        metrics=LearningCycleMetrics(
            experiences_discovered=10,
            experiences_claimed=8,
            findings_processed=20,
        ),
    )

    assert updated.metrics.experiences_discovered == 10
    assert updated.metrics.experiences_claimed == 8


def test_new_learning_cycle_has_no_started_at():
    cycle = LearningCycle()

    assert cycle.status == LearningCycleStatus.PENDING
    assert cycle.started_at is None
    assert cycle.completed_at is None


def test_running_learning_cycle_can_have_started_at():
    started_at = datetime.now(timezone.utc)

    cycle = LearningCycle(
        status=LearningCycleStatus.RUNNING,
        started_at=started_at,
    )

    assert cycle.started_at == started_at


def test_completed_cycle_requires_valid_timestamp_order():
    started_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    completed_at = datetime(2026, 1, 2, tzinfo=timezone.utc)

    cycle = LearningCycle(
        status=LearningCycleStatus.COMPLETED,
        started_at=started_at,
        completed_at=completed_at,
    )

    assert cycle.completed_at == completed_at


def test_cycle_rejects_completion_before_start():
    started_at = datetime(2026, 1, 2, tzinfo=timezone.utc)
    completed_at = datetime(2026, 1, 1, tzinfo=timezone.utc)

    with pytest.raises(
        ValueError,
        match="completed_at cannot be earlier than started_at",
    ):
        LearningCycle(
            started_at=started_at,
            completed_at=completed_at,
        )


def test_pending_cycle_can_have_no_timestamps():
    cycle = LearningCycle(
        status=LearningCycleStatus.PENDING,
        started_at=None,
        completed_at=None,
    )

    assert cycle.started_at is None
    assert cycle.completed_at is None


def test_learning_experience_status_values():
    assert LearningExperienceStatus.DISCOVERED.value == "discovered"
    assert LearningExperienceStatus.PROCESSED.value == "processed"
    assert LearningExperienceStatus.FAILED.value == "failed"
