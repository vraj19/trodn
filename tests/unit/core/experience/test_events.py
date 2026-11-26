
import pytest
from dataclasses import FrozenInstanceError

from trodn_core.experience import ExecutionEvent, EventType


pytestmark = pytest.mark.experience


def test_execution_event_creation():
    event = ExecutionEvent(
        experience_id="exp-1",
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.TOOL_CALL,
        name="search",
        input={"query": "Trodn"}
    )

    assert event.experience_id == "exp-1"
    assert event.agent_id == "agent-1"
    assert event.sequence_number == 0
    assert event.event_type == EventType.TOOL_CALL


def test_event_is_immutable():
    event = ExecutionEvent(
        experience_id="exp-1",
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.ACTION,
        name="inspect"
    )

    with pytest.raises(FrozenInstanceError):
        event.name = "modified"


def test_event_payload_is_immutable():
    event = ExecutionEvent(
        experience_id="exp-1",
        agent_id="agent-1",
        sequence_number=0,
        event_type=EventType.TOOL_CALL,
        name="search",
        input={"query": "Trodn"}
    )

    with pytest.raises(TypeError):
        event.input["query"] = "changed"


def test_negative_sequence_number_rejected():
    with pytest.raises(ValueError):
        ExecutionEvent(
            experience_id="exp-1",
            agent_id="agent-1",
            sequence_number=-1,
            event_type=EventType.ACTION,
            name="inspect"
        )


def test_delegation_event():
    event = ExecutionEvent(
        experience_id="parent-exp",
        agent_id="coordinator",
        sequence_number=1,
        event_type=EventType.DELEGATION,
        name="delegate_research",
        output={"child_experience_id": "child-exp"}
    )

    assert event.event_type == EventType.DELEGATION
