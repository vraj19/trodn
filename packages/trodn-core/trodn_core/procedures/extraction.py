
from abc import ABC, abstractmethod
from dataclasses import dataclass

from trodn_core.diagnosis.models import Finding
from trodn_core.procedures.models import Procedure, ProcedureVersion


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
