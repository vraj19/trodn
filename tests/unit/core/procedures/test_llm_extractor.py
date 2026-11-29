
import pytest

from trodn_core.diagnosis.models import Finding, FindingType
from trodn_core.llm.models import (
    StructuredGenerationResponse,
)
from trodn_core.procedures.llm_extractor import LLMProcedureExtractor
from trodn_core.procedures.models import ProcedureVersionStatus

pytestmark = pytest.mark.procedures

class FakeLLMClient:
    def __init__(self, data: dict):
        self.data = data
        self.request = None
        self.call_count = 0

    async def generate(self, request):
        raise NotImplementedError

    async def generate_structured(self, request):
        self.request = request
        self.call_count += 1

        return StructuredGenerationResponse(
            data=self.data,
            model="test-model",
            provider="test",
        )


@pytest.fixture
def findings():
    return (
        Finding(
            finding_type=FindingType.SUCCESS,
            description="Retrying transient failures improved task completion.",
            evidence_event_ids=("event-1", "event-2"),
            code="test code"
        ),
        Finding(
            finding_type=FindingType.INEFFICIENCY,
            description="The agent repeated the same failed request unnecessarily.",
            evidence_event_ids=("event-3",),
            code="test code"
        ),
    )


@pytest.fixture
def procedure_data():
    return {
        "name": "Handle transient request failures",
        "description": "A reusable process for recovering from transient request failures.",
        "steps": [
            {
                "instruction": "Identify whether the request failure is transient.",
                "condition": None,
                "expected_result": "The failure is classified.",
            },
            {
                "instruction": "Retry the request with a bounded retry policy.",
                "condition": "The failure is transient.",
                "expected_result": "The request succeeds or the retry limit is reached.",
            },
        ],
        "applicability": ["Transient request failures"],
        "preconditions": ["The request can safely be retried"],
        "expected_outcomes": ["Successful recovery or controlled termination"],
        "constraints": ["Do not retry indefinitely"],
        "warnings": ["Avoid retrying non-idempotent operations without safeguards"],
    }


@pytest.mark.asyncio
async def test_extracts_draft_procedure(findings, procedure_data):
    client = FakeLLMClient(procedure_data)
    extractor = LLMProcedureExtractor(client=client, model="test-model")

    results = await extractor.extract(findings)

    assert len(results) == 1

    result = results[0]
    assert result.procedure.name == procedure_data["name"]
    assert result.procedure.description == procedure_data["description"]

    assert len(result.version.steps) == 2
    assert result.version.steps[0].instruction == (
        "Identify whether the request failure is transient."
    )
    assert result.version.steps[1].condition == "The failure is transient."

    assert result.version.status == ProcedureVersionStatus.DRAFT
    assert result.version.procedure_id == result.procedure.id
    assert result.version.version == 1

    assert result.version.source_finding_ids == tuple(
        finding.id for finding in findings
    )

    assert result.version.applicability == ("Transient request failures",)
    assert result.version.preconditions == (
        "The request can safely be retried",
    )
    assert result.version.constraints == ("Do not retry indefinitely",)


@pytest.mark.asyncio
async def test_passes_findings_to_llm(findings, procedure_data):
    client = FakeLLMClient(procedure_data)
    extractor = LLMProcedureExtractor(client=client, model="test-model")

    await extractor.extract(findings)

    assert client.call_count == 1
    assert client.request.model == "test-model"
    assert client.request.schema_name == "procedure_candidate"

    user_message = client.request.messages[1].content
    for finding in findings:
        assert finding.id in user_message
        assert finding.description in user_message


@pytest.mark.asyncio
async def test_empty_findings_returns_no_candidates(procedure_data):
    client = FakeLLMClient(procedure_data)
    extractor = LLMProcedureExtractor(client=client, model="test-model")

    results = await extractor.extract(())

    assert results == ()
    assert client.call_count == 0


@pytest.mark.asyncio
async def test_rejects_response_without_steps(findings, procedure_data):
    procedure_data["steps"] = []

    client = FakeLLMClient(procedure_data)
    extractor = LLMProcedureExtractor(client=client, model="test-model")

    with pytest.raises(ValueError, match="at least one step"):
        await extractor.extract(findings)


@pytest.mark.asyncio
async def test_rejects_empty_procedure_name(findings, procedure_data):
    procedure_data["name"] = " "

    client = FakeLLMClient(procedure_data)
    extractor = LLMProcedureExtractor(client=client, model="test-model")

    with pytest.raises(ValueError, match="name"):
        await extractor.extract(findings)


@pytest.mark.asyncio
async def test_rejects_invalid_step(findings, procedure_data):
    procedure_data["steps"][0]["instruction"] = ""

    client = FakeLLMClient(procedure_data)
    extractor = LLMProcedureExtractor(client=client, model="test-model")

    with pytest.raises(ValueError, match="instruction"):
        await extractor.extract(findings)


def test_rejects_empty_model(procedure_data):
    client = FakeLLMClient(procedure_data)

    with pytest.raises(ValueError, match="model"):
        LLMProcedureExtractor(client=client, model=" ")


def test_rejects_invalid_max_output_tokens(procedure_data):
    client = FakeLLMClient(procedure_data)

    with pytest.raises(ValueError, match="max_output_tokens"):
        LLMProcedureExtractor(
            client=client,
            model="test-model",
            max_output_tokens=0,
        )


# Tests for extract_from_experience (success-based extraction)

@pytest.fixture
def success_experience():
    """Create a sample successful experience."""
    from trodn_core.experience.models import Experience

    return Experience(
        agent_id="agent-123",
        task="Fetch customer data from API",
        task_type="data_retrieval",
    )


@pytest.fixture
def success_events():
    """Create sample execution events from a successful run."""
    from trodn_core.experience.events import ExecutionEvent, EventType

    return (
        ExecutionEvent(
            experience_id="exp-1",
            agent_id="agent-123",
            sequence_number=0,
            event_type=EventType.TOOL_CALL,
            name="fetch_customer",
            input={"customer_id": "cust-789"},
            output={"status_code": 429},
            metadata={"attempt": 1},
        ),
        ExecutionEvent(
            experience_id="exp-1",
            agent_id="agent-123",
            sequence_number=1,
            event_type=EventType.DECISION,
            name="retry_decision",
            input={"error": "rate_limited", "attempt": 1},
            output={"decision": "retry_with_backoff"},
            metadata={},
        ),
        ExecutionEvent(
            experience_id="exp-1",
            agent_id="agent-123",
            sequence_number=2,
            event_type=EventType.TOOL_CALL,
            name="fetch_customer",
            input={"customer_id": "cust-789"},
            output={"status_code": 200, "data": "customer_info"},
            metadata={"attempt": 2, "backoff_ms": 1000},
        ),
    )


@pytest.fixture
def success_outcome():
    """Create a successful outcome."""
    from trodn_core.experience.outcomes import Outcome, OutcomeStatus

    return Outcome(
        experience_id="exp-1",
        status=OutcomeStatus.SUCCESS,
        summary="Successfully retrieved customer data after rate-limit recovery",
    )


@pytest.mark.asyncio
async def test_extract_from_experience_success(
    success_experience, success_events, success_outcome, procedure_data
):
    """Test extracting a procedure from a successful execution."""
    client = FakeLLMClient(procedure_data)
    extractor = LLMProcedureExtractor(client=client, model="test-model")

    results = await extractor.extract_from_experience(
        success_experience, success_events, success_outcome
    )

    assert len(results) == 1
    result = results[0]

    assert result.procedure.name == procedure_data["name"]
    assert result.version.status == ProcedureVersionStatus.DRAFT
    assert result.version.source_finding_ids == ()  # No findings for success-based
    assert result.version.procedure_id == result.procedure.id


@pytest.mark.asyncio
async def test_extract_from_experience_formats_correctly(
    success_experience, success_events, success_outcome, procedure_data
):
    """Test that execution data is correctly formatted for LLM."""
    client = FakeLLMClient(procedure_data)
    extractor = LLMProcedureExtractor(client=client, model="test-model")

    await extractor.extract_from_experience(
        success_experience, success_events, success_outcome
    )

    assert client.call_count == 1
    user_message = client.request.messages[1].content

    # Verify key execution data is in the prompt
    assert success_experience.task in user_message
    assert success_outcome.status.value in user_message
    assert success_outcome.summary in user_message
    assert "fetch_customer" in user_message
    assert "rate_limited" in user_message
    assert "retry_with_backoff" in user_message


@pytest.mark.asyncio
async def test_extract_from_experience_empty_events():
    """Test that empty events returns no candidates."""
    from trodn_core.experience.models import Experience
    from trodn_core.experience.outcomes import Outcome, OutcomeStatus

    client = FakeLLMClient({})
    extractor = LLMProcedureExtractor(client=client, model="test-model")

    experience = Experience(agent_id="agent-1", task="test task")
    outcome = Outcome(
        experience_id=experience.id, status=OutcomeStatus.SUCCESS
    )

    results = await extractor.extract_from_experience(
        experience, (), outcome
    )

    assert results == ()
    assert client.call_count == 0


@pytest.mark.asyncio
async def test_extract_from_experience_non_success_outcome(
    success_experience, success_events, procedure_data
):
    """Test extraction from non-success outcome (should still work if called)."""
    from trodn_core.experience.outcomes import Outcome, OutcomeStatus

    client = FakeLLMClient(procedure_data)
    extractor = LLMProcedureExtractor(client=client, model="test-model")

    # Create a failure outcome
    failure_outcome = Outcome(
        experience_id=success_experience.id,
        status=OutcomeStatus.FAILURE,
        summary="Task failed",
    )

    # The method should still extract if called, even with non-success outcome
    # (the coordinator logic will gate whether to call it)
    results = await extractor.extract_from_experience(
        success_experience, success_events, failure_outcome
    )

    assert len(results) == 1


@pytest.mark.asyncio
async def test_extract_from_experience_rejects_response_without_steps(
    success_experience, success_events, success_outcome, procedure_data
):
    """Test rejection when LLM returns invalid steps."""
    procedure_data["steps"] = []

    client = FakeLLMClient(procedure_data)
    extractor = LLMProcedureExtractor(client=client, model="test-model")

    with pytest.raises(ValueError, match="at least one step"):
        await extractor.extract_from_experience(
            success_experience, success_events, success_outcome
        )
