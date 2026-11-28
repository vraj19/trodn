import pytest

from trodn_core.diagnosis.generator import DiagnosisGenerator
from trodn_core.diagnosis.models import Diagnosis
from trodn_core.experience.events import ExecutionEvent, EventType
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome, OutcomeStatus


pytestmark = pytest.mark.diagnosis

class FakeDiagnosisGenerator(DiagnosisGenerator):

    async def generate(
        self,
        experience,
        events,
        outcome,
    ):
        return Diagnosis(
            experience_id=experience.id,
            summary="Execution completed successfully.",
        )


@pytest.mark.asyncio
async def test_diagnosis_generator_contract():
    experience = Experience(
        agent_id="agent-1",
        task="Process customer request",
    )

    outcome = Outcome(
        experience_id=experience.id,
        status=OutcomeStatus.SUCCESS,
    )

    events = (
        ExecutionEvent(
            experience_id=experience.id,
            agent_id="agent-1",
            sequence_number=0,
            event_type=EventType.ACTION,
            name="process_request",
        ),
    )

    generator = FakeDiagnosisGenerator()

    diagnosis = await generator.generate(
        experience=experience,
        events=events,
        outcome=outcome,
    )

    assert isinstance(diagnosis, Diagnosis)
    assert diagnosis.experience_id == experience.id
    assert diagnosis.summary