from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trodn import Trodn
from trodn_core.experience.events import EventType
from trodn_core.experience.outcomes import OutcomeStatus

pytestmark = pytest.mark.sdk

class FakeExperienceRepository:
    def __init__(self):
        self.saved = []
        self.updated = []

    def save(self, experience):
        self.saved.append(experience)

    def update(self, experience):
        self.updated.append(experience)


class FakeEventRepository:
    def __init__(self):
        self.saved = []

    def save(self, event):
        self.saved.append(event)


class FakeOutcomeRepository:
    def __init__(self):
        self.saved = []

    def save(self, outcome):
        self.saved.append(outcome)


@pytest.fixture
def recording_repositories():
    return (
        FakeExperienceRepository(),
        FakeEventRepository(),
        FakeOutcomeRepository(),
    )


@pytest.fixture
def trodn(recording_repositories):
    experiences, events, outcomes = recording_repositories

    client = Trodn(
        experience_repository=experiences,
        event_repository=events,
        outcome_repository=outcomes,
    )

    return client, experiences, events, outcomes


def test_start_experience_persists_it(trodn):
    client, experiences, _, _ = trodn

    handle = client.experience(
        "Research a topic",
        agent_id="agent-1",
        context={"source": "test"},
    )

    assert len(experiences.saved) == 1
    assert experiences.saved[0] == handle.experience
    assert handle.experience.task == "Research a topic"
    assert handle.experience.agent_id == "agent-1"
    assert handle.experience.metadata["context"] == {
        "source": "test",
    }


def test_record_event_persists_event_and_increments_sequence(trodn):
    client, _, events, _ = trodn

    handle = client.experience(
        "Research a topic",
        agent_id="agent-1",
    )

    first = handle.record_event(
        "search_started",
        event_type=EventType.ACTION,
        input={"query": "Trodn"},
    )
    second = handle.record_event(
        "search_completed",
        output={"result_count": 3},
    )

    assert len(events.saved) == 2
    assert first.sequence_number == 0
    assert second.sequence_number == 1
    assert first.experience_id == handle.experience.id
    assert first.agent_id == "agent-1"
    assert dict(first.input) == {"query": "Trodn"}
    assert dict(second.output) == {"result_count": 3}


def test_finish_updates_experience_and_saves_outcome(trodn):
    client, experiences, _, outcomes = trodn

    handle = client.experience(
        "Research a topic",
        agent_id="agent-1",
    )

    outcome = handle.finish(
        OutcomeStatus.SUCCESS,
        summary="Research completed.",
    )

    assert len(experiences.updated) == 1
    assert experiences.updated[0].completed_at is not None
    assert experiences.updated[0].id == handle.experience.id

    assert len(outcomes.saved) == 1
    assert outcomes.saved[0] == outcome
    assert outcome.experience_id == handle.experience.id
    assert outcome.status == OutcomeStatus.SUCCESS
    assert outcome.summary == "Research completed."


def test_context_manager_records_failure_on_exception(trodn):
    client, experiences, _, outcomes = trodn

    with pytest.raises(ValueError, match="tool failed"):
        with client.experience(
            "Research a topic",
            agent_id="agent-1",
        ) as handle:
            handle.record_event("tool_started")
            raise ValueError("tool failed")

    assert len(experiences.updated) == 1
    assert len(outcomes.saved) == 1
    assert outcomes.saved[0].status == OutcomeStatus.FAILURE
    assert outcomes.saved[0].summary == "tool failed"


def test_context_manager_does_not_finish_success_automatically(trodn):
    client, experiences, _, outcomes = trodn

    with client.experience(
        "Research a topic",
        agent_id="agent-1",
    ) as handle:
        handle.record_event("completed_work")

    assert experiences.updated == []
    assert outcomes.saved == []


def test_cannot_record_event_after_finish(trodn):
    client, _, _, _ = trodn

    handle = client.experience(
        "Research a topic",
        agent_id="agent-1",
    )
    handle.finish(OutcomeStatus.SUCCESS)

    with pytest.raises(RuntimeError, match="already been finished"):
        handle.record_event("late_event")


def test_cannot_finish_twice(trodn):
    client, _, _, _ = trodn

    handle = client.experience(
        "Research a topic",
        agent_id="agent-1",
    )
    handle.finish(OutcomeStatus.SUCCESS)

    with pytest.raises(RuntimeError, match="already been finished"):
        handle.finish(OutcomeStatus.FAILURE)


def test_recording_requires_all_repositories():
    with pytest.raises(ValueError, match="must be provided together"):
        Trodn(
            experience_repository=FakeExperienceRepository(),
        )


def test_recording_unavailable_without_repositories():
    client = Trodn(procedure_retriever=Mock())

    with pytest.raises(RuntimeError, match="recording repositories"):
        client.experience(
            "Research a topic",
            agent_id="agent-1",
        )

def test_experience_handle_uses_configured_retriever(
    recording_repositories,
):
    experiences, events, outcomes = recording_repositories

    retriever = Mock()
    retriever.retrieve.return_value = SimpleNamespace(
        procedures=(),
    )

    client = Trodn(
        procedure_retriever=retriever,
        experience_repository=experiences,
        event_repository=events,
        outcome_repository=outcomes,
    )

    handle = client.experience(
        "Research a topic",
        agent_id="agent-1",
    )

    assert handle.recall() == ()
    retriever.retrieve.assert_called_once()

    query = retriever.retrieve.call_args.args[0]

    assert query.task_description == "Research a topic"
    assert query.agent_id == "agent-1"