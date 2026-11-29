
from abc import ABC, abstractmethod
from dataclasses import dataclass

from trodn_core.diagnosis.models import Finding
from trodn_core.procedures.models import Procedure, ProcedureVersion
from trodn_core.experience.models import Experience
from trodn_core.experience.events import ExecutionEvent
from trodn_core.experience.outcomes import Outcome


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """A candidate procedure generated during extraction."""

    procedure: Procedure
    version: ProcedureVersion


class ProcedureExtractor(ABC):
    """Defines the asynchronous procedure extraction contract."""

    @abstractmethod
    async def extract(
        self,
        findings: tuple[Finding, ...],
    ) -> tuple[ExtractionResult, ...]:
        """
        Extract zero or more candidate procedures from findings.

        Each candidate should initially have DRAFT status.
        """
        raise NotImplementedError

    async def extract_from_experience(
        self,
        experience: Experience,
        events: tuple[ExecutionEvent, ...],
        outcome: Outcome,
    ) -> tuple[ExtractionResult, ...]:
        """
        Extract zero or more candidate procedures from successful execution evidence.

        Analyzes execution patterns, tool sequences, and recovery strategies
        from a successful run to identify reusable procedures.

        Returns procedures only if meaningful, non-trivial strategies are identified.
        Can legitimately return () even from successful executions if no
        generalizable pattern exists.

        Base implementation returns empty tuple (override in subclasses).
        """
        return ()
