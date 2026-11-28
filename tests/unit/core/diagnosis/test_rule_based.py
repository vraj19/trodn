import pytest

from trodn_core.diagnosis.models import FindingType
from trodn_core.diagnosis.rule_based import RuleBasedDiagnosisGenerator
from trodn_core.experience.events import ExecutionEvent, EventType
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome, OutcomeStatus

pytestmark = pytest.mark.diagnosis

@pytest.fixture
def experience():
    return Experience(
        agent_id="agent-1",
        task="Process customer request",
    )


@pytest.fixture
def generator():
    return RuleBasedDiagnosisGenerator()


def make_event(
    experience,
    name,
    event_type,
    sequence_number=0,
    input=None,
    output=None,
):
    return ExecutionEvent(
        experience_id=experience.id,
        agent_id=experience.agent_id,
        sequence_number=sequence_number,
        event_type=event_type,
        name=name,
        input=input or {},
        output=output or {},
    )


def make_outcome(experience, status):
    return Outcome(
        experience_id=experience.id,
        status=status,
    )


@pytest.mark.asyncio
async def test_clean_success_produces_no_findings(
    generator,
    experience,
):
    events = (
        make_event(
            experience,
            "process_request",
            EventType.ACTION,
        ),
    )

    diagnosis = await generator.generate(
        experience,
        events,
        make_outcome(experience, OutcomeStatus.SUCCESS),
    )

    assert diagnosis.findings == ()
    assert diagnosis.summary == "No notable findings."
    assert diagnosis.evaluator == "rules-v1"


@pytest.mark.asyncio
async def test_error_event_produces_failure_with_event_id(
    generator,
    experience,
):
    event = make_event(
        experience,
        "api_request",
        EventType.ERROR,
    )

    diagnosis = await generator.generate(
        experience,
        (event,),
        make_outcome(experience, OutcomeStatus.FAILURE),
    )

    assert len(diagnosis.findings) == 1

    finding = diagnosis.findings[0]

    assert finding.finding_type == FindingType.FAILURE
    assert finding.code == "execution_error"
    assert finding.evidence_event_ids == (event.id,)


@pytest.mark.asyncio
async def test_identical_tool_call_and_output_produces_inefficiency(
    generator,
    experience,
):
    events = (
        make_event(
            experience,
            "search_customer",
            EventType.TOOL_CALL,
            sequence_number=0,
            input={"customer_id": "123"},
            output={"name": "Customer A"},
        ),
        make_event(
            experience,
            "search_customer",
            EventType.TOOL_CALL,
            sequence_number=1,
            input={"customer_id": "123"},
            output={"name": "Customer A"},
        ),
    )

    diagnosis = await generator.generate(
        experience,
        events,
        make_outcome(experience, OutcomeStatus.SUCCESS),
    )

    assert len(diagnosis.findings) == 1

    finding = diagnosis.findings[0]

    assert finding.finding_type == FindingType.INEFFICIENCY
    assert finding.code == "repeated_tool_call"
    assert finding.evidence_event_ids == (
        events[0].id,
        events[1].id,
    )


@pytest.mark.asyncio
async def test_same_tool_call_with_different_output_produces_no_finding(
    generator,
    experience,
):
    events = (
        make_event(
            experience,
            "search_customer",
            EventType.TOOL_CALL,
            sequence_number=0,
            input={"customer_id": "123"},
            output={"name": "Customer A"},
        ),
        make_event(
            experience,
            "search_customer",
            EventType.TOOL_CALL,
            sequence_number=1,
            input={"customer_id": "123"},
            output={"name": "Customer B"},
        ),
    )

    diagnosis = await generator.generate(
        experience,
        events,
        make_outcome(experience, OutcomeStatus.SUCCESS),
    )

    assert diagnosis.findings == ()


@pytest.mark.asyncio
async def test_rejects_outcome_from_different_experience(
    generator,
    experience,
):
    other_experience = Experience(
        agent_id="agent-2",
        task="Another task",
    )

    outcome = make_outcome(
        other_experience,
        OutcomeStatus.SUCCESS,
    )

    with pytest.raises(ValueError, match="outcome"):
        await generator.generate(experience, (), outcome)


@pytest.mark.asyncio
async def test_rejects_event_from_different_experience(
    generator,
    experience,
):
    other_experience = Experience(
        agent_id="agent-2",
        task="Another task",
    )

    event = make_event(
        other_experience,
        "process_request",
        EventType.ACTION,
    )

    outcome = make_outcome(experience, OutcomeStatus.SUCCESS)

    with pytest.raises(ValueError, match="events"):
        await generator.generate(
            experience,
            (event,),
            outcome,
        )


@pytest.mark.asyncio
async def test_events_are_processed_in_sequence_order(
    generator,
    experience,
):
    later_event = make_event(
        experience,
        "api_request",
        EventType.ERROR,
        sequence_number=2,
    )

    earlier_event = make_event(
        experience,
        "database_request",
        EventType.ERROR,
        sequence_number=1,
    )

    diagnosis = await generator.generate(
        experience,
        (later_event, earlier_event),
        make_outcome(experience, OutcomeStatus.FAILURE),
    )

    assert [
        finding.evidence_event_ids[0]
        for finding in diagnosis.findings
    ] == [
        earlier_event.id,
        later_event.id,
    ]