from abc import ABC, abstractmethod

from trodn_core.diagnosis.models import Diagnosis
from trodn_core.experience.events import ExecutionEvent
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome


class DiagnosisGenerator(ABC):
    """Generate a diagnosis from an agent execution."""

    @abstractmethod
    async def generate(
        self,
        experience: Experience,
        events: tuple[ExecutionEvent, ...],
        outcome: Outcome,
    ) -> Diagnosis:
        """Analyze an execution and return its diagnosis."""
        raise NotImplementedError