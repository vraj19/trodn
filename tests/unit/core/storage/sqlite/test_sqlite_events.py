
import sqlite3
from datetime import datetime, timezone

import pytest

from trodn_core.experience.events import (
    EventType,
    ExecutionEvent,
)
from trodn_core.experience.models import Experience
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.experiences import (
    SQLiteExperienceRepository,
)
from trodn_core.storage.sqlite.events import (
    SQLiteExecutionEventRepository,
)


pytestmark = pytest.mark.sqlite


@pytest.fixture
def repositories(tmp_path):
    database = SQLiteDatabase(tmp_path / "trodn.db")

    return (
        SQLiteExperienceRepository(database),
        SQLiteExecutionEventRepository(database),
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


def test_save_and_get_event(repositories, experience):
    _, repository = repositories

    event = ExecutionEvent(
        experience_id=experience.id,
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.ACTION,
        name="research_started",
    )

    repository.save(event)

    assert repository.get(event.id) == event


def test_get_returns_none_for_missing_event(repositories):
    _, repository = repositories

    assert repository.get("missing-id") is None


def test_event_payloads_are_preserved(repositories, experience):
    _, repository = repositories

    event = ExecutionEvent(
        experience_id=experience.id,
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.TOOL_CALL,
        name="search",
        input={"query": "Trodn"},
        output={"results": ["result-1", "result-2"]},
        metadata={"duration_ms": 250},
    )

    repository.save(event)

    retrieved = repository.get(event.id)

    assert dict(retrieved.input) == dict(event.input)
    assert dict(retrieved.output) == dict(event.output)
    assert dict(retrieved.metadata) == dict(event.metadata)


def test_event_type_is_preserved(repositories, experience):
    _, repository = repositories

    event = ExecutionEvent(
        experience_id=experience.id,
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.DELEGATION,
        name="delegate_task",
    )

    repository.save(event)

    retrieved = repository.get(event.id)

    assert retrieved.event_type == EventType.DELEGATION


def test_datetime_timezone_is_preserved(repositories, experience):
    _, repository = repositories

    occurred_at = datetime(
        2026, 1, 1, 10, 0, tzinfo=timezone.utc
    )

    event = ExecutionEvent(
        experience_id=experience.id,
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.ACTION,
        name="started",
        occurred_at=occurred_at,
    )

    repository.save(event)

    retrieved = repository.get(event.id)

    assert retrieved.occurred_at == occurred_at


def test_get_by_experience_ids(repositories):
    experience_repository, event_repository = repositories

    first = Experience(agent_id="agent-1", task="Task 1")
    second = Experience(agent_id="agent-2", task="Task 2")

    experience_repository.save(first)
    experience_repository.save(second)

    first_event = ExecutionEvent(
        experience_id=first.id,
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.ACTION,
        name="first_action",
    )

    second_event = ExecutionEvent(
        experience_id=second.id,
        agent_id="agent-2",
        sequence_number=0,
        event_type=EventType.ACTION,
        name="second_action",
    )

    event_repository.save(first_event)
    event_repository.save(second_event)

    retrieved = event_repository.get_by_experience_ids(
        (first.id, second.id)
    )

    assert len(retrieved) == 2
    assert {event.id for event in retrieved} == {
        first_event.id,
        second_event.id,
    }


def test_events_are_returned_in_sequence_order(
    repositories,
    experience,
):
    _, repository = repositories

    second = ExecutionEvent(
        experience_id=experience.id,
        agent_id="agent-1",
        sequence_number=2,
        event_type=EventType.ACTION,
        name="second",
    )

    first = ExecutionEvent(
        experience_id=experience.id,
        agent_id="agent-1",
        sequence_number=1,
        event_type=EventType.ACTION,
        name="first",
    )

    repository.save(second)
    repository.save(first)

    retrieved = repository.get_by_experience_ids(
        (experience.id,)
    )

    assert tuple(event.sequence_number for event in retrieved) == (
        1,
        2,
    )


def test_duplicate_sequence_number_raises(
    repositories,
    experience,
):
    _, repository = repositories

    first = ExecutionEvent(
        experience_id=experience.id,
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.ACTION,
        name="first",
    )

    second = ExecutionEvent(
        experience_id=experience.id,
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.ACTION,
        name="second",
    )

    repository.save(first)

    with pytest.raises(sqlite3.IntegrityError):
        repository.save(second)


def test_duplicate_event_id_raises(repositories, experience):
    _, repository = repositories

    event = ExecutionEvent(
        experience_id=experience.id,
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.ACTION,
        name="first",
    )

    repository.save(event)

    duplicate = ExecutionEvent(
        id=event.id,
        experience_id=experience.id,
        agent_id="agent-1",
        sequence_number=1,
        event_type=EventType.ACTION,
        name="second",
    )

    with pytest.raises(sqlite3.IntegrityError):
        repository.save(duplicate)


def test_cannot_save_event_for_missing_experience(repositories):
    _, repository = repositories

    event = ExecutionEvent(
        experience_id="missing-experience",
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.ACTION,
        name="action",
    )

    with pytest.raises(sqlite3.IntegrityError):
        repository.save(event)


def test_get_by_experience_ids_empty_input(repositories):
    _, repository = repositories

    assert repository.get_by_experience_ids(()) == ()

def test_get_by_name_returns_matching_events_in_sequence_order(tmp_path):
    database = SQLiteDatabase(tmp_path / "events.db")

    experience_repository = SQLiteExperienceRepository(database)
    repository = SQLiteExecutionEventRepository(database)

    experience = Experience(
        agent_id="agent-1",
        task="Test event ordering",
    )
    experience_repository.save(experience)

    first = ExecutionEvent(
        experience_id=experience.id,
        agent_id=experience.agent_id,
        sequence_number=1,
        event_type=EventType.ACTION,
        name="procedure_applied",
    )

    second = ExecutionEvent(
        experience_id=experience.id,
        agent_id=experience.agent_id,
        sequence_number=0,
        event_type=EventType.ACTION,
        name="procedure_applied",
    )

    unrelated = ExecutionEvent(
        experience_id=experience.id,
        agent_id=experience.agent_id,
        sequence_number=2,
        event_type=EventType.ACTION,
        name="tool_called",
    )

    repository.save(first)
    repository.save(unrelated)
    repository.save(second)

    result = repository.get_by_name("procedure_applied")

    assert result == (second, first)




from trodn_core.experience.events import (
    PROCEDURE_APPLIED_EVENT_NAME,
)


def test_save_persists_procedure_version_id(
    repositories,
    experience,
):
    _, repository = repositories

    event = ExecutionEvent(
        experience_id=experience.id,
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.OBSERVATION,
        name=PROCEDURE_APPLIED_EVENT_NAME,
        input={
            "procedure_version_id": "version-1",
            "followed": True,
        },
    )

    repository.save(event)

    with repository.database.connect() as connection:
        row = connection.execute(
            """
            SELECT procedure_version_id
            FROM execution_events
            WHERE id = ?
            """,
            (event.id,),
        ).fetchone()

    assert row["procedure_version_id"] == "version-1"


def test_get_by_procedure_version_ids(repositories):
    experience_repository, repository = repositories

    events = []

    for index, version_id in enumerate(
        ("version-1", "version-2", "version-1")
    ):
        item = Experience(
            agent_id="agent-1",
            task=f"Task {index}",
        )
        experience_repository.save(item)

        event = ExecutionEvent(
            experience_id=item.id,
            agent_id="agent-1",
            sequence_number=0,
            event_type=EventType.OBSERVATION,
            name=PROCEDURE_APPLIED_EVENT_NAME,
            input={
                "procedure_version_id": version_id,
                "followed": True,
            },
        )

        repository.save(event)
        events.append(event)

    result = repository.get_by_procedure_version_ids(
        ("version-1",)
    )

    assert len(result) == 2
    assert {event.id for event in result} == {
        events[0].id,
        events[2].id,
    }
    assert all(
        event.procedure_version_id == "version-1"
        for event in result
    )


def test_get_by_procedure_version_ids_empty(repositories):
    _, repository = repositories

    assert repository.get_by_procedure_version_ids(()) == ()


def test_non_application_event_has_no_procedure_version(
    repositories,
    experience,
):
    _, repository = repositories

    event = ExecutionEvent(
        experience_id=experience.id,
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.ACTION,
        name="execute_query",
    )

    repository.save(event)

    result = repository.get(event.id)

    assert result is not None
    assert result.procedure_version_id is None
