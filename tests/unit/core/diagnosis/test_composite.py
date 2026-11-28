
import pytest

from trodn_core.diagnosis.composite import CompositeDiagnosisGenerator
from trodn_core.diagnosis.generator import DiagnosisGenerator
from trodn_core.diagnosis.models import (
    Diagnosis,
    Finding,
    FindingSource,
    FindingType,
)
from trodn_core.experience.events import ExecutionEvent, EventType
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome, OutcomeStatus

pytestmark = pytest.mark.diagnosis

class FakeDiagnosisGenerator(DiagnosisGenerator):
    def __init__(self, diagnosis):
        self.diagnosis = diagnosis
        self.calls = 0

    async def generate(self, experience, events, outcome):
        self.calls += 1
        return self.diagnosis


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
        event_type=EventType.ERROR,
        name="api_request",
    )


@pytest.fixture
def outcome(experience):
    return Outcome(
        experience_id=experience.id,
        status=OutcomeStatus.FAILURE,
    )


@pytest.mark.asyncio
async def test_combines_rule_and_llm_findings(
    experience,
    event,
    outcome,
):
    observed = Finding(
        finding_type=FindingType.FAILURE,
        description="API request failed.",
        code="execution_error",
        source=FindingSource.OBSERVED,
        evidence_event_ids=(event.id,),
    )

    inferred = Finding(
        finding_type=FindingType.RISK,
        description="The execution may lack a recovery strategy.",
        code="missing_recovery_strategy",
        source=FindingSource.INFERRED,
        evidence_event_ids=(event.id,),
        confidence=0.85,
    )

    rule_generator = FakeDiagnosisGenerator(
        Diagnosis(
            experience_id=experience.id,
            summary="Identified 1 finding.",
            findings=(observed,),
            evaluator="rules-v1",
        )
    )

    llm_generator = FakeDiagnosisGenerator(
        Diagnosis(
            experience_id=experience.id,
            summary="Identified a potential recovery risk.",
            findings=(inferred,),
            evaluator="test-provider:test-model",
        )
    )

    generator = CompositeDiagnosisGenerator(
        rule_based_generator=rule_generator,
        llm_based_generator=llm_generator,
    )

    diagnosis = await generator.generate(
        experience,
        (event,),
        outcome,
    )

    assert len(diagnosis.findings) == 2
    assert diagnosis.findings == (observed, inferred)
    assert diagnosis.evaluator == "composite-v1"
    assert "Identified 1 finding." in diagnosis.summary
    assert rule_generator.calls == 1
    assert llm_generator.calls == 1


@pytest.mark.asyncio
async def test_observed_finding_takes_precedence_over_duplicate_inferred(
    experience,
    event,
    outcome,
):
    observed = Finding(
        finding_type=FindingType.FAILURE,
        description="Execution error observed.",
        code="execution_error",
        source=FindingSource.OBSERVED,
        evidence_event_ids=(event.id,),
    )

    inferred = Finding(
        finding_type=FindingType.FAILURE,
        description="The execution likely failed.",
        code="execution_error",
        source=FindingSource.INFERRED,
        evidence_event_ids=(event.id,),
        confidence=0.9,
    )

    rule_generator = FakeDiagnosisGenerator(
        Diagnosis(
            experience_id=experience.id,
            findings=(observed,),
        )
    )

    llm_generator = FakeDiagnosisGenerator(
        Diagnosis(
            experience_id=experience.id,
            findings=(inferred,),
        )
    )

    generator = CompositeDiagnosisGenerator(
        rule_based_generator=rule_generator,
        llm_based_generator=llm_generator,
    )

    diagnosis = await generator.generate(
        experience,
        (event,),
        outcome,
    )

    assert len(diagnosis.findings) == 1
    assert diagnosis.findings[0] == observed
    assert diagnosis.findings[0].source == FindingSource.OBSERVED


@pytest.mark.asyncio
async def test_same_code_with_different_evidence_is_preserved(
    experience,
    event,
    outcome,
):
    another_event = ExecutionEvent(
        experience_id=experience.id,
        agent_id=experience.agent_id,
        sequence_number=1,
        event_type=EventType.ERROR,
        name="database_request",
    )

    observed = Finding(
        finding_type=FindingType.FAILURE,
        description="API request failed.",
        code="execution_error",
        source=FindingSource.OBSERVED,
        evidence_event_ids=(event.id,),
    )

    inferred = Finding(
        finding_type=FindingType.FAILURE,
        description="Database request also failed.",
        code="execution_error",
        source=FindingSource.INFERRED,
        evidence_event_ids=(another_event.id,),
    )

    rule_generator = FakeDiagnosisGenerator(
        Diagnosis(
            experience_id=experience.id,
            findings=(observed,),
        )
    )

    llm_generator = FakeDiagnosisGenerator(
        Diagnosis(
            experience_id=experience.id,
            findings=(inferred,),
        )
    )

    generator = CompositeDiagnosisGenerator(
        rule_based_generator=rule_generator,
        llm_based_generator=llm_generator,
    )

    diagnosis = await generator.generate(
        experience,
        (event, another_event),
        outcome,
    )

    assert len(diagnosis.findings) == 2


@pytest.mark.asyncio
async def test_rejects_diagnosis_from_different_experience(
    experience,
    event,
    outcome,
):
    other_experience = Experience(
        agent_id="agent-2",
        task="Another task",
    )

    rule_generator = FakeDiagnosisGenerator(
        Diagnosis(experience_id=experience.id)
    )

    llm_generator = FakeDiagnosisGenerator(
        Diagnosis(experience_id=other_experience.id)
    )

    generator = CompositeDiagnosisGenerator(
        rule_based_generator=rule_generator,
        llm_based_generator=llm_generator,
    )

    with pytest.raises(ValueError, match="LLM-based diagnosis"):
        await generator.generate(
            experience,
            (event,),
            outcome,
        )


@pytest.mark.asyncio
async def test_preserves_llm_metadata(
    experience,
    event,
    outcome,
):
    rule_generator = FakeDiagnosisGenerator(
        Diagnosis(
            experience_id=experience.id,
            evaluator="rules-v1",
        )
    )

    llm_generator = FakeDiagnosisGenerator(
        Diagnosis(
            experience_id=experience.id,
            evaluator="openai:gpt-test",
            metadata={
                "provider": "openai",
                "model": "gpt-test",
            },
        )
    )

    generator = CompositeDiagnosisGenerator(
        rule_based_generator=rule_generator,
        llm_based_generator=llm_generator,
    )

    diagnosis = await generator.generate(
        experience,
        (event,),
        outcome,
    )

    assert diagnosis.metadata["components"] == {
        "rule_based": "rules-v1",
        "llm_based": "openai:gpt-test",
    }

    assert diagnosis.metadata["llm_metadata"] == {
        "provider": "openai",
        "model": "gpt-test",
    }
