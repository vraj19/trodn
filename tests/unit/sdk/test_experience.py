
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from trodn import Trodn
from trodn_core.experience.events import EventType
from trodn_core.experience.outcomes import OutcomeStatus
from types import SimpleNamespace
from unittest.mock import Mock

from trodn_core.experience.models import Experience
from trodn.experience import ExperienceHandle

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
    experience_repo, event_repo, outcome_repo = recording_repositories

    return Trodn(
        experience_repository=experience_repo,
        event_repository=event_repo,
        outcome_repository=outcome_repo,
    )


def test_start_experience_persists_it(trodn, recording_repositories):
    experience_repo, _, _ = recording_repositories

    handle = trodn.experience(
        "Analyse customer churn",
        agent_id="churn-agent",
        task_type="analysis",
        context={"customer_id": "123"},
    )

    assert handle.experience.task == "Analyse customer churn"
    assert handle.experience.agent_id == "churn-agent"
    assert handle.experience.task_type == "analysis"
    assert handle.experience.metadata["context"] == {"customer_id": "123"}

    assert len(experience_repo.saved) == 1
    assert experience_repo.saved[0] == handle.experience


def test_record_event_persists_event(trodn, recording_repositories):
    _, event_repo, _ = recording_repositories

    handle = trodn.experience(
        "Analyse customer churn",
        agent_id="churn-agent",
    )

    event = handle.record_event(
        "fetch_customer_data",
        event_type=EventType.ACTION,
        input={"customer_id": "123"},
        output={"records_found": 10},
        metadata={"source": "crm"},
    )

    assert len(event_repo.saved) == 1
    assert event_repo.saved[0] == event

    assert event.experience_id == handle.experience.id
    assert event.agent_id == "churn-agent"
    assert event.sequence_number == 0
    assert event.name == "fetch_customer_data"
    assert event.input == {"customer_id": "123"}
    assert event.output == {"records_found": 10}
    assert event.metadata == {"source": "crm"}


def test_record_event_increments_sequence_number(
    trodn,
    recording_repositories,
):
    _, event_repo, _ = recording_repositories

    handle = trodn.experience(
        "Analyse customer churn",
        agent_id="churn-agent",
    )

    first = handle.record_event("fetch_data")
    second = handle.record_event("run_model")
    third = handle.record_event("generate_report")

    assert [event.sequence_number for event in event_repo.saved] == [
        0,
        1,
        2,
    ]

    assert first.sequence_number == 0
    assert second.sequence_number == 1
    assert third.sequence_number == 2


def test_record_event_uses_empty_mappings_by_default(
    trodn,
    recording_repositories,
):
    _, event_repo, _ = recording_repositories

    handle = trodn.experience(
        "Analyse customer churn",
        agent_id="churn-agent",
    )

    event = handle.record_event("run_model")

    assert event.input == {}
    assert event.output == {}
    assert event.metadata == {}
    assert event_repo.saved == [event]


def test_finish_updates_experience_and_saves_outcome(
    trodn,
    recording_repositories,
):
    experience_repo, _, outcome_repo = recording_repositories

    handle = trodn.experience(
        "Analyse customer churn",
        agent_id="churn-agent",
    )

    original_started_at = handle.experience.started_at

    outcome = handle.finish(
        OutcomeStatus.SUCCESS,
        summary="Churn analysis completed",
    )

    assert len(experience_repo.updated) == 1

    completed = experience_repo.updated[0]

    assert completed.id == handle.experience.id
    assert completed.started_at == original_started_at
    assert completed.completed_at is not None
    assert completed.completed_at.tzinfo is not None

    assert handle.experience == completed

    assert len(outcome_repo.saved) == 1
    assert outcome_repo.saved[0] == outcome
    assert outcome.experience_id == completed.id
    assert outcome.status == OutcomeStatus.SUCCESS
    assert outcome.summary == "Churn analysis completed"


def test_finish_without_summary(trodn, recording_repositories):
    _, _, outcome_repo = recording_repositories

    handle = trodn.experience(
        "Analyse customer churn",
        agent_id="churn-agent",
    )

    outcome = handle.finish(OutcomeStatus.SUCCESS)

    assert outcome.summary is None
    assert outcome_repo.saved == [outcome]


def test_context_manager_records_failure_on_exception(
    trodn,
    recording_repositories,
):
    experience_repo, _, outcome_repo = recording_repositories

    with pytest.raises(ValueError, match="Model execution failed"):
        with trodn.experience(
            "Analyse customer churn",
            agent_id="churn-agent",
        ) as experience:
            experience.record_event("run_model")
            raise ValueError("Model execution failed")

    assert len(experience_repo.updated) == 1
    assert len(outcome_repo.saved) == 1

    outcome = outcome_repo.saved[0]

    assert outcome.status == OutcomeStatus.FAILURE
    assert outcome.summary == "Model execution failed"


def test_context_manager_does_not_auto_finish_on_success(
    trodn,
    recording_repositories,
):
    experience_repo, _, outcome_repo = recording_repositories

    with trodn.experience(
        "Analyse customer churn",
        agent_id="churn-agent",
    ) as handle:
        handle.record_event("run_model")

    assert experience_repo.updated == []
    assert outcome_repo.saved == []


def test_cannot_record_event_after_finish(trodn):
    handle = trodn.experience(
        "Analyse customer churn",
        agent_id="churn-agent",
    )

    handle.finish(OutcomeStatus.SUCCESS)

    with pytest.raises(
        RuntimeError,
        match="already been finished",
    ):
        handle.record_event("another_event")


def test_cannot_finish_twice(trodn):
    handle = trodn.experience(
        "Analyse customer churn",
        agent_id="churn-agent",
    )

    handle.finish(OutcomeStatus.SUCCESS)

    with pytest.raises(
        RuntimeError,
        match="already been finished",
    ):
        handle.finish(OutcomeStatus.FAILURE)


def test_cannot_enter_finished_experience(trodn):
    handle = trodn.experience(
        "Analyse customer churn",
        agent_id="churn-agent",
    )

    handle.finish(OutcomeStatus.SUCCESS)

    with pytest.raises(
        RuntimeError,
        match="already been finished",
    ):
        handle.__enter__()


def test_recall_retrieves_and_delivers_procedures():
    experience = Experience(
        agent_id="agent-1",
        task="Research API rate limits",
        task_type="research",
        metadata={"context": {"source": "test"}},
    )

    procedure = SimpleNamespace(
        id="procedure-1",
        name="API rate limit recovery",
    )
    version = SimpleNamespace(
        id="version-1",
        procedure_id="procedure-1",
    )
    retrieved = SimpleNamespace(
        procedure=procedure,
        version=version,
    )

    retriever = Mock()
    retriever.retrieve.return_value = SimpleNamespace(
        procedures=(retrieved,),
    )

    experience_repository = FakeExperienceRepository()
    event_repository = FakeEventRepository()
    outcome_repository = FakeOutcomeRepository()

    handle = ExperienceHandle(
        experience=experience,
        experience_repository=experience_repository,
        event_repository=event_repository,
        outcome_repository=outcome_repository,
        procedure_retriever=retriever,
    )

    deliveries = handle.recall(
        context={"tenant": "acme"},
        max_results=3,
    )

    assert len(deliveries) == 1
    assert deliveries[0].retrieved_procedure is retrieved
    assert deliveries[0].procedure_id == "procedure-1"
    assert deliveries[0].procedure_version_id == "version-1"

    query = retriever.retrieve.call_args.args[0]

    assert query.task_description == "Research API rate limits"
    assert query.agent_id == "agent-1"
    assert query.task_type == "research"
    assert query.context == {
        "source": "test",
        "tenant": "acme",
    }
    assert query.max_results == 3

    assert len(event_repository.saved) == 1
    assert event_repository.saved[0].name == "procedure_delivered"


def test_recall_returns_empty_tuple_when_no_procedures_found():
    experience = Experience(
        agent_id="agent-1",
        task="Research a topic",
    )

    retriever = Mock()
    retriever.retrieve.return_value = SimpleNamespace(
        procedures=(),
    )

    handle = ExperienceHandle(
        experience=experience,
        experience_repository=FakeExperienceRepository(),
        event_repository=FakeEventRepository(),
        outcome_repository=FakeOutcomeRepository(),
        procedure_retriever=retriever,
    )

    assert handle.recall() == ()


def test_recall_requires_configured_retriever():
    experience = Experience(
        agent_id="agent-1",
        task="Research a topic",
    )

    handle = ExperienceHandle(
        experience=experience,
        experience_repository=FakeExperienceRepository(),
        event_repository=FakeEventRepository(),
        outcome_repository=FakeOutcomeRepository(),
    )

    with pytest.raises(RuntimeError, match="no procedure_retriever configured"):
        handle.recall()


def test_cannot_recall_after_experience_is_finished():
    experience = Experience(
        agent_id="agent-1",
        task="Research a topic",
    )

    retriever = Mock()
    retriever.retrieve.return_value = SimpleNamespace(procedures=())

    handle = ExperienceHandle(
        experience=experience,
        experience_repository=FakeExperienceRepository(),
        event_repository=FakeEventRepository(),
        outcome_repository=FakeOutcomeRepository(),
        procedure_retriever=retriever,
    )

    handle.finish(OutcomeStatus.SUCCESS)

    with pytest.raises(RuntimeError, match="already been finished"):
        handle.recall()

    retriever.retrieve.assert_not_called()