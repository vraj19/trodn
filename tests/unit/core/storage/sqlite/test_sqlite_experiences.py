
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone, timedelta

import pytest

from trodn_core.experience.models import Experience
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.experiences import (
    SQLiteExperienceRepository,
)


pytestmark = pytest.mark.sqlite


@pytest.fixture
def repository(tmp_path):
    database = SQLiteDatabase(
        tmp_path / "trodn.db"
    )
    return SQLiteExperienceRepository(database)


def test_save_and_get_experience(repository):
    experience = Experience(
        agent_id="agent-1",
        task="Research a topic",
    )

    repository.save(experience)

    retrieved = repository.get(experience.id)

    assert retrieved == experience


def test_get_returns_none_for_missing_experience(repository):
    assert repository.get("missing-id") is None


def test_duplicate_id_raises_integrity_error(repository):
    experience = Experience(
        agent_id="agent-1",
        task="Research a topic",
    )

    repository.save(experience)

    with pytest.raises(sqlite3.IntegrityError):
        repository.save(experience)


def test_get_many_preserves_requested_order(repository):
    first = Experience(agent_id="agent-1", task="Task 1")
    second = Experience(agent_id="agent-1", task="Task 2")

    repository.save(first)
    repository.save(second)

    retrieved = repository.get_many(
        (second.id, first.id)
    )

    assert retrieved == (second, first)


def test_get_many_ignores_missing_ids(repository):
    experience = Experience(
        agent_id="agent-1",
        task="Research a topic",
    )

    repository.save(experience)

    retrieved = repository.get_many(
        (experience.id, "missing-id")
    )

    assert retrieved == (experience,)


def test_get_many_empty_input(repository):
    assert repository.get_many(()) == ()


def test_datetime_timezone_is_preserved(repository):
    started_at = datetime(
        2026, 1, 1, 10, 0, tzinfo=timezone.utc
    )

    experience = Experience(
        agent_id="agent-1",
        task="Research a topic",
        started_at=started_at,
    )

    repository.save(experience)

    retrieved = repository.get(experience.id)

    assert retrieved.started_at == started_at


def test_metadata_is_preserved(repository):
    experience = Experience(
        agent_id="agent-1",
        task="Research a topic",
        metadata={"source": "test", "attempt": 2},
    )

    repository.save(experience)

    retrieved = repository.get(experience.id)

    assert retrieved.metadata == experience.metadata


def test_parent_experience_relationship(repository):
    parent = Experience(
        agent_id="orchestrator",
        task="Complete research",
    )

    child = Experience(
        agent_id="researcher",
        task="Research topic",
        parent_experience_id=parent.id,
        root_experience_id=parent.id,
    )

    repository.save(parent)
    repository.save(child)

    retrieved = repository.get(child.id)

    assert retrieved.parent_experience_id == parent.id
    assert retrieved.root_experience_id == parent.id


def test_cannot_save_child_without_parent(repository):
    child = Experience(
        agent_id="researcher",
        task="Research topic",
        parent_experience_id="missing-parent",
        root_experience_id="missing-parent",
    )

    with pytest.raises(sqlite3.IntegrityError):
        repository.save(child)




def test_update_experience(repository):
    experience = Experience(
        agent_id="agent-1",
        task="Research a topic",
        metadata={"source": "test"},
    )
    repository.save(experience)

    completed_at = experience.started_at + timedelta(seconds=1)

    updated = replace(
        experience,
        completed_at=completed_at,
        metadata={
            "source": "test",
            "result": "completed",
        },
    )

    repository.update(updated)

    retrieved = repository.get(experience.id)

    assert retrieved == updated
    assert retrieved.completed_at == completed_at
    assert retrieved.metadata == {
        "source": "test",
        "result": "completed",
    }

def test_update_preserves_existing_experience_id(
    repository,
):
    experience = Experience(
        agent_id="agent-1",
        task="Research a topic",
        metadata={"source": "test"},
    )
    repository.save(experience)

    updated = replace(
        experience,
        completed_at=datetime.now(timezone.utc),
    )

    repository.update(updated)

    retrieved = repository.get(experience.id)

    assert retrieved.id == experience.id


def test_update_does_not_insert_missing_experience(repository):
    experience = Experience(
        id="missing-experience",
        agent_id="agent-1",
        task="Missing experience",
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    completed_at = experience.started_at.replace(
        year=experience.started_at.year + 1
    )
    missing = replace(experience, completed_at=completed_at)

    with pytest.raises(
        ValueError,
        match="Experience not found",
    ):
        repository.update(missing)

    assert repository.get("missing-experience") is None


def test_update_can_set_completed_at_back_to_none(
    repository,
):
    experience = Experience(
        agent_id="agent-1",
        task="Research a topic",
        metadata={"source": "test"},
    )
    repository.save(experience)

    completed = replace(
        experience,
        completed_at=datetime.now(timezone.utc),
    )
    repository.update(completed)

    reopened = replace(
        completed,
        completed_at=None,
    )
    repository.update(reopened)

    retrieved = repository.get(experience.id)

    assert retrieved.completed_at is None
