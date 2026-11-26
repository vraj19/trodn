
from dataclasses import replace
import pytest
from datetime import datetime, timezone

from trodn_core.learning.models import (
    LearningCycle,
    LearningCycleStatus,
    LearningTrigger,
    LearningCycleMetrics,
)
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.learning_cycles import (
    SQLiteLearningCycleRepository,
)

import sqlite3

pytestmark = pytest.mark.sqlite

@pytest.fixture
def repository(tmp_path):
    database = SQLiteDatabase(tmp_path / "trodn.db")
    return SQLiteLearningCycleRepository(database)


def create_cycle(**kwargs):
    defaults = {
        "experience_ids": ("exp-1", "exp-2"),
        "diagnosis_ids": ("diag-1",),
        "candidate_procedure_ids": ("proc-1",),
        "metadata": {"source": "test"},
    }
    defaults.update(kwargs)
    return LearningCycle(**defaults)


def test_save_and_get_cycle(repository):
    cycle = create_cycle()

    repository.save(cycle)
    retrieved = repository.get(cycle.id)

    assert retrieved == cycle


def test_get_missing_cycle_returns_none(repository):
    assert repository.get("missing") is None


def test_save_duplicate_cycle_raises_integrity_error(repository):
    cycle = create_cycle()

    repository.save(cycle)

    with pytest.raises(sqlite3.IntegrityError):
        repository.save(cycle)


def test_round_trip_preserves_status_and_trigger(repository):
    cycle = create_cycle(
        status=LearningCycleStatus.RUNNING,
        trigger=LearningTrigger.FINDING_THRESHOLD,
    )

    repository.save(cycle)
    retrieved = repository.get(cycle.id)

    assert retrieved.status == LearningCycleStatus.RUNNING
    assert retrieved.trigger == LearningTrigger.FINDING_THRESHOLD


def test_round_trip_preserves_linked_ids(repository):
    cycle = create_cycle(
        experience_ids=("exp-1", "exp-2"),
        diagnosis_ids=("diag-1", "diag-2"),
        candidate_procedure_ids=("proc-1", "proc-2"),
    )

    repository.save(cycle)
    retrieved = repository.get(cycle.id)

    assert retrieved.experience_ids == cycle.experience_ids
    assert retrieved.diagnosis_ids == cycle.diagnosis_ids
    assert retrieved.candidate_procedure_ids == cycle.candidate_procedure_ids


def test_round_trip_preserves_metadata(repository):
    cycle = create_cycle(
        metadata={
            "source": "test",
            "config": {"threshold": 20},
        }
    )

    repository.save(cycle)
    retrieved = repository.get(cycle.id)

    assert retrieved.metadata == cycle.metadata


def test_update_cycle(repository):
    started_at = datetime.now(timezone.utc)
    cycle = create_cycle(started_at=started_at)
    repository.save(cycle)

    updated = replace(
        cycle,
        status=LearningCycleStatus.COMPLETED,
        completed_at=started_at,
        candidate_procedure_ids=("proc-1", "proc-2"),
        metadata={"source": "test", "completed": True},
    )

    repository.update(updated)

    retrieved = repository.get(cycle.id)

    assert retrieved == updated


def test_update_preserves_immutable_fields(repository):
    cycle = create_cycle()
    repository.save(cycle)

    updated = replace(
        cycle,
        status=LearningCycleStatus.RUNNING,
        experience_ids=("exp-3",),
    )

    repository.update(updated)

    retrieved = repository.get(cycle.id)

    assert retrieved.id == cycle.id
    assert retrieved.trigger == cycle.trigger
    assert retrieved.started_at == cycle.started_at


def test_update_missing_cycle_raises_value_error(repository):
    cycle = create_cycle()

    with pytest.raises(ValueError, match="Learning cycle not found"):
        repository.update(cycle)


def test_empty_collections_round_trip(repository):
    cycle = create_cycle(
        experience_ids=(),
        diagnosis_ids=(),
        candidate_procedure_ids=(),
        metadata={},
    )

    repository.save(cycle)
    retrieved = repository.get(cycle.id)

    assert retrieved.experience_ids == ()
    assert retrieved.diagnosis_ids == ()
    assert retrieved.candidate_procedure_ids == ()
    assert retrieved.metadata == {}


def test_round_trip_preserves_completion_timestamp(repository):
    completed_at = datetime.now(timezone.utc)

    cycle = create_cycle(
        status=LearningCycleStatus.COMPLETED,
        started_at=completed_at,
        completed_at=completed_at,
    )

    repository.save(cycle)
    retrieved = repository.get(cycle.id)

    assert retrieved.completed_at == completed_at

def test_pending_cycle_with_no_started_at_round_trips(repository):
    cycle = create_cycle(started_at=None)

    repository.save(cycle)
    retrieved = repository.get(cycle.id)

    assert retrieved == cycle
    assert retrieved.started_at is None

def test_round_trip_preserves_metrics(repository):
    metrics = LearningCycleMetrics(
        experiences_discovered=10,
        experiences_claimed=8,
        diagnoses_processed=6,
        findings_processed=12,
        procedures_extracted=4,
        procedures_matched=2,
        versions_validated=3,
    )
    cycle = create_cycle(metrics=metrics)

    repository.save(cycle)
    retrieved = repository.get(cycle.id)

    assert retrieved.metrics == metrics

def test_round_trip_preserves_timezone_aware_timestamps(repository):
    started_at = datetime(2026, 11, 25, 10, 30, tzinfo=timezone.utc)
    completed_at = datetime(2026, 11, 25, 10, 35, tzinfo=timezone.utc)

    cycle = create_cycle(
        started_at=started_at,
        completed_at=completed_at,
        status=LearningCycleStatus.COMPLETED,
    )

    repository.save(cycle)
    retrieved = repository.get(cycle.id)

    assert retrieved.started_at == started_at
    assert retrieved.completed_at == completed_at
    assert retrieved.started_at.tzinfo == timezone.utc