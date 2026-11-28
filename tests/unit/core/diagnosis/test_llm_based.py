
import pytest

from trodn_core.diagnosis.llm_based import LLMBasedDiagnosisGenerator
from trodn_core.diagnosis.models import FindingSource, FindingType
from trodn_core.experience.events import ExecutionEvent, EventType
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome, OutcomeStatus
from trodn_core.llm import StructuredGenerationResponse, TokenUsage


pytestmark = pytest.mark.diagnosis

class FakeLLMClient:
    def __init__(self, data):
        self.data = data
        self.request = None

    async def generate(self, request):
        raise NotImplementedError

    async def generate_structured(self, request):
        self.request = request

        return StructuredGenerationResponse(
            data=self.data,
            model="test-model",
            provider="test-provider",
            usage=TokenUsage(
                input_tokens=100,
                output_tokens=50,
                total_tokens=150,
            ),
        )


@pytest.fixture
def experience():
    return Experience(
        agent_id="agent-1",
        task="Process customer request",
    )


@pytest.fixture
def event(experience):
    return ExecutionEvent(
        experience_id=experience.id,
        agent_id=experience.agent_id,
        sequence_number=0,
        event_type=EventType.TOOL_CALL,
        name="search_customer",
        input={"customer_id": "123"},
        output={"error": "Customer service unavailable"},
    )


@pytest.fixture
def outcome(experience):
    return Outcome(
        experience_id=experience.id,
        status=OutcomeStatus.FAILURE,
        summary="Customer lookup failed.",
    )


@pytest.fixture
def response_data(event):
    return {
        "summary": "The customer lookup failed due to service unavailability.",
        "findings": [
            {
                "finding_type": "failure",
                "code": "service_unavailable",
                "description": (
                    "The customer lookup service was unavailable."
                ),
                "evidence_event_ids": [event.id],
                "confidence": 0.95,
            }
        ],
    }


@pytest.fixture
def client(response_data):
    return FakeLLMClient(response_data)


@pytest.fixture
def generator(client):
    return LLMBasedDiagnosisGenerator(
        client=client,
        model="test-model",
    )


@pytest.mark.asyncio
async def test_generates_inferred_diagnosis(
    generator,
    experience,
    event,
    outcome,
):
    diagnosis = await generator.generate(
        experience,
        (event,),
        outcome,
    )

    assert diagnosis.experience_id == experience.id
    assert diagnosis.summary
    assert diagnosis.evaluator == "test-provider:test-model"

    assert len(diagnosis.findings) == 1

    finding = diagnosis.findings[0]

    assert finding.finding_type == FindingType.FAILURE
    assert finding.code == "service_unavailable"
    assert finding.source == FindingSource.INFERRED
    assert finding.evidence_event_ids == (event.id,)
    assert finding.confidence == 0.95


@pytest.mark.asyncio
async def test_uses_structured_generation(
    generator,
    client,
    experience,
    event,
    outcome,
):
    await generator.generate(
        experience,
        (event,),
        outcome,
    )

    assert client.request is not None
    assert client.request.model == "test-model"
    assert client.request.schema_name == "execution_diagnosis"
    assert client.request.json_schema["type"] == "object"


@pytest.mark.asyncio
async def test_includes_execution_context_in_request(
    generator,
    client,
    experience,
    event,
    outcome,
):
    await generator.generate(
        experience,
        (event,),
        outcome,
    )

    user_message = client.request.messages[1]

    assert experience.task in user_message.content
    assert event.id in user_message.content
    assert outcome.status.value in user_message.content


@pytest.mark.asyncio
async def test_records_token_usage(
    generator,
    experience,
    event,
    outcome,
):
    diagnosis = await generator.generate(
        experience,
        (event,),
        outcome,
    )

    assert diagnosis.metadata["usage"] == {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
    }


@pytest.mark.asyncio
async def test_allows_empty_findings(
    client,
    experience,
    event,
    outcome,
):
    client.data = {
        "summary": "No additional findings identified.",
        "findings": [],
    }

    generator = LLMBasedDiagnosisGenerator(
        client=client,
        model="test-model",
    )

    diagnosis = await generator.generate(
        experience,
        (event,),
        outcome,
    )

    assert diagnosis.findings == ()


@pytest.mark.asyncio
async def test_rejects_unknown_evidence_event_id(
    client,
    experience,
    event,
    outcome,
):
    client.data["findings"][0]["evidence_event_ids"] = [
        "unknown-event"
    ]

    generator = LLMBasedDiagnosisGenerator(
        client=client,
        model="test-model",
    )

    with pytest.raises(ValueError, match="unknown evidence event"):
        await generator.generate(
            experience,
            (event,),
            outcome,
        )


@pytest.mark.asyncio
async def test_rejects_finding_without_evidence(
    client,
    experience,
    event,
    outcome,
):
    client.data["findings"][0]["evidence_event_ids"] = []

    generator = LLMBasedDiagnosisGenerator(
        client=client,
        model="test-model",
    )

    with pytest.raises(ValueError, match="at least one event"):
        await generator.generate(
            experience,
            (event,),
            outcome,
        )


@pytest.mark.asyncio
async def test_rejects_success_finding(
    client,
    experience,
    event,
    outcome,
):
    client.data["findings"][0]["finding_type"] = "success"

    generator = LLMBasedDiagnosisGenerator(
        client=client,
        model="test-model",
    )

    with pytest.raises(ValueError, match="Unsupported LLM finding type"):
        await generator.generate(
            experience,
            (event,),
            outcome,
        )


@pytest.mark.asyncio
async def test_rejects_outcome_from_different_experience(
    generator,
    experience,
    event,
):
    other_experience = Experience(
        agent_id="agent-2",
        task="Another task",
    )

    outcome = Outcome(
        experience_id=other_experience.id,
        status=OutcomeStatus.SUCCESS,
    )

    with pytest.raises(ValueError, match="outcome"):
        await generator.generate(
            experience,
            (event,),
            outcome,
        )


@pytest.mark.asyncio
async def test_rejects_event_from_different_experience(
    generator,
    experience,
    outcome,
):
    other_experience = Experience(
        agent_id="agent-2",
        task="Another task",
    )

    event = ExecutionEvent(
        experience_id=other_experience.id,
        agent_id=other_experience.agent_id,
        sequence_number=0,
        event_type=EventType.ACTION,
        name="another_action",
    )

    with pytest.raises(ValueError, match="events"):
        await generator.generate(
            experience,
            (event,),
            outcome,
        )


def test_rejects_empty_model():
    with pytest.raises(ValueError, match="model"):
        LLMBasedDiagnosisGenerator(
            client=FakeLLMClient({}),
            model=" ",
        )


def test_rejects_invalid_max_output_tokens():
    with pytest.raises(ValueError, match="max_output_tokens"):
        LLMBasedDiagnosisGenerator(
            client=FakeLLMClient({}),
            model="test-model",
            max_output_tokens=0,
        )
