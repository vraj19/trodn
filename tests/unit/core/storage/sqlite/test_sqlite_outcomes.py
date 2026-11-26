
import sqlite3
from datetime import datetime, timezone

import pytest

from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import (
    Outcome,
    OutcomeStatus,
)
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.experiences import (
    SQLiteExperienceRepository,
)
from trodn_core.storage.sqlite.outcomes import (
    SQLiteOutcomeRepository,
)


pytestmark = pytest.mark.sqlite


@pytest.fixture
def repositories(tmp_path):
    database = SQLiteDatabase(tmp_path / "trodn.db")

    return (
        SQLiteExperienceRepository(database),
        SQLiteOutcomeRepository(database),
    )


@pytest.fixture
def experience(repositories):
    experience_repository, _ = repositories

    item = Experience(
        agent_id="agent-1",
        task="Research a topic",
    )

    experience_repository.save(item)

    return item


def test_save_and_get_outcome(repositories, experience):
    _, repository = repositories

    outcome = Outcome(
        experience_id=experience.id,
        status=OutcomeStatus.SUCCESS,
        summary="Task completed successfully.",
        evaluator="test-evaluator",
    )

    repository.save(outcome)

    assert repository.get_by_experience_id(
        experience.id
    ) == outcome


def test_get_returns_none_for_missing_outcome(repositories):
    _, repository = repositories

    assert repository.get_by_experience_id("missing-id") is None


def test_outcome_status_is_preserved(repositories, experience):
    _, repository = repositories

    outcome = Outcome(
        experience_id=experience.id,
        status=OutcomeStatus.PARTIAL_SUCCESS,
    )

    repository.save(outcome)

    retrieved = repository.get_by_experience_id(experience.id)

    assert retrieved.status == OutcomeStatus.PARTIAL_SUCCESS


def test_datetime_timezone_is_preserved(repositories, experience):
    _, repository = repositories

    evaluated_at = datetime(
        2026, 1, 1, 10, 0, tzinfo=timezone.utc
    )

    outcome = Outcome(
        experience_id=experience.id,
        evaluated_at=evaluated_at,
    )

    repository.save(outcome)

    retrieved = repository.get_by_experience_id(experience.id)

    assert retrieved.evaluated_at == evaluated_at


def test_evidence_event_ids_are_preserved(repositories, experience):
    _, repository = repositories

    outcome = Outcome(
        experience_id=experience.id,
        evidence_event_ids=("event-1", "event-2"),
    )

    repository.save(outcome)

    retrieved = repository.get_by_experience_id(experience.id)

    assert retrieved.evidence_event_ids == ("event-1", "event-2")


def test_metrics_and_metadata_are_preserved(repositories, experience):
    _, repository = repositories

    outcome = Outcome(
        experience_id=experience.id,
        metrics={
            "duration_seconds": 12.5,
            "tool_calls": 3,
        },
        metadata={"model": "test-model"},
    )

    repository.save(outcome)

    retrieved = repository.get_by_experience_id(experience.id)

    assert dict(retrieved.metrics) == dict(outcome.metrics)
    assert dict(retrieved.metadata) == dict(outcome.metadata)


def test_save_updates_existing_outcome(repositories, experience):
    _, repository = repositories

    first = Outcome(
        experience_id=experience.id,
        status=OutcomeStatus.UNKNOWN,
        summary="Initial evaluation",
    )

    updated = Outcome(
        experience_id=experience.id,
        status=OutcomeStatus.SUCCESS,
        summary="Final evaluation",
        evaluator="second-evaluator",
    )

    repository.save(first)
    repository.save(updated)

    retrieved = repository.get_by_experience_id(experience.id)

    assert retrieved.status == OutcomeStatus.SUCCESS
    assert retrieved.summary == "Final evaluation"
    assert retrieved.evaluator == "second-evaluator"


def test_cannot_save_outcome_for_missing_experience(repositories):
    _, repository = repositories

    outcome = Outcome(
        experience_id="missing-experience",
        status=OutcomeStatus.FAILURE,
    )

    with pytest.raises(sqlite3.IntegrityError):
        repository.save(outcome)


def test_default_outcome_values_are_preserved(repositories, experience):
    _, repository = repositories

    outcome = Outcome(experience_id=experience.id)

    repository.save(outcome)

    retrieved = repository.get_by_experience_id(experience.id)

    assert retrieved.status == OutcomeStatus.UNKNOWN
    assert retrieved.summary is None
    assert retrieved.evaluator is None
    assert retrieved.evidence_event_ids == ()
    assert dict(retrieved.metrics) == {}
    assert dict(retrieved.metadata) == {}
