
from typing import Protocol
from collections.abc import Collection

from trodn_core.experience.events import ExecutionEvent
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome
from trodn_core.diagnosis.models import Diagnosis
from trodn_core.learning.models import LearningCycle, LearningExperienceStatus
from trodn_core.procedures.models import Procedure, ProcedureVersion, ProcedureVersionStatus
from trodn_core.retrieval.embeddings import StoredEmbedding


class ExperienceRepository(Protocol):
    """Persistence contract for agent experiences."""

    def get(self, experience_id: str) -> Experience | None:
        ...

    def get_many(
        self,
        experience_ids: tuple[str, ...],
    ) -> tuple[Experience, ...]:
        ...

    def save(self, experience: Experience) -> None:
        ...

    def get_eligible_for_learning(self) -> tuple[Experience, ...]:
        """Return experiences eligible for a new learning cycle."""
        ...

    def update(self, experience: Experience) -> None:
        """Update an existing experience."""
        ...

class DiagnosisRepository(Protocol):
    """Persistence contract for experience diagnoses."""

    def get(self, diagnosis_id: str) -> Diagnosis | None:
        ...

    def get_by_experience_ids(
        self,
        experience_ids: tuple[str, ...],
    ) -> tuple[Diagnosis, ...]:
        ...

    def save(self, diagnosis: Diagnosis) -> None:
        ...

    def get_by_finding_ids(
        self,
        finding_ids: Collection[str],
    ) -> tuple[Diagnosis, ...]:
        """Return diagnoses containing any of the supplied finding IDs."""
        ...

class ExecutionEventRepository(Protocol):
    """Persistence contract for execution events."""

    def get(self, event_id: str) -> ExecutionEvent | None:
        ...

    def get_by_name(
        self,
        name: str,
    ) -> tuple[ExecutionEvent, ...]:
        """Return execution events matching the given name."""
        ...

    def get_by_experience_ids(
        self,
        experience_ids: tuple[str, ...],
    ) -> tuple[ExecutionEvent, ...]:
        ...

    def save(self, event: ExecutionEvent) -> None:
        ...

    def get_by_procedure_version_ids(
        self,
        procedure_version_ids: Collection[str],
    ) -> tuple[ExecutionEvent, ...]:
        """Return procedure application events for the supplied versions."""
        ...


class OutcomeRepository(Protocol):
    """Persistence contract for evaluated experience outcomes."""

    def get_by_experience_id(
        self,
        experience_id: str,
    ) -> Outcome | None:
        ...

    def save(self, outcome: Outcome) -> None:
        ...


class ProcedureRepository(Protocol):
    """Persistence contract for procedures and their versions."""

    def save(self, procedure: Procedure) -> None:
        ...

    def update(self, procedure: Procedure) -> None:
        ...

    def save_version(self, version: ProcedureVersion) -> None:
        ...

    def update_version(self, version: ProcedureVersion) -> None:
        ...

    def get(self, procedure_id: str) -> Procedure | None:
        ...

    def get_version(
        self,
        version_id: str,
    ) -> ProcedureVersion | None:
        ...

    def get_versions(
        self,
        procedure_id: str,
    ) -> tuple[ProcedureVersion, ...]:
        ...

    def get_versions_by_status(
        self,
        status: ProcedureVersionStatus,
    ) -> tuple[ProcedureVersion, ...]:
        ...

    def get_all(self) -> tuple[Procedure, ...]:
        ...

    def search(
        self,
        query: str,
        limit: int,
        statuses: tuple[ProcedureVersionStatus, ...] = (
            ProcedureVersionStatus.VALIDATED,
        ),
    ) -> tuple[ProcedureVersion, ...]:
        """Search procedure versions by relevance and eligible status."""
        ...


class LearningCycleRepository(Protocol):
    """Persistence contract for learning-cycle records."""

    def save(self, cycle: LearningCycle) -> None:
        ...

    def get(self, cycle_id: str) -> LearningCycle | None:
        ...

    def update(self, cycle: LearningCycle) -> None:
        ...


class LearningClaimRepository(Protocol):
    """Persistence contract for learning experience claims."""

    def claim(
        self,
        experience_ids: tuple[str, ...],
        learning_cycle_id: str,
    ) -> tuple[str, ...]:
        """
        Atomically claim available experiences.

        Returns only the experience IDs successfully claimed.
        """
        ...

    def release(
        self,
        learning_cycle_id: str,
    ) -> None:
        """Release all claims belonging to a learning cycle."""
        ...


class LearningCycleExperienceRepository(Protocol):
    def record(
        self,
        learning_cycle_id: str,
        experience_ids: tuple[str, ...],
    ) -> None:
        ...

    def update_status(
        self,
        learning_cycle_id: str,
        experience_id: str,
        status: LearningExperienceStatus,
    ) -> None:
        ...

    def get_processed_experience_ids(
        self,
    ) -> tuple[str, ...]:
        ...


class EmbeddingRepository(Protocol):
    """Persistence contract for procedure embeddings."""

    def save(self, embedding: StoredEmbedding) -> None:
        ...

    def get(self, procedure_version_id: str) -> StoredEmbedding | None:
        ...

    def delete(self, procedure_version_id: str) -> None:
        ...

    def get_all(self) -> tuple[StoredEmbedding, ...]:
        ...
