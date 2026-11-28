from collections.abc import Mapping
from pathlib import Path
from typing import Any

from trodn.experience import ExperienceHandle
from trodn.errors import TrodnClosedError, TrodnNotConfiguredError
from trodn_core.experience.models import Experience
from trodn_core.learning.coordinator import LearningCoordinator
from trodn_core.learning.models import LearningCycle
from trodn_core.retrieval.embeddings import EmbeddingProvider
from trodn_core.retrieval.models import RetrievalQuery, RetrievalResult
from trodn_core.retrieval.retriever import ProcedureRetriever
from trodn_core.storage.repositories import (
    ExecutionEventRepository,
    ExperienceRepository,
    OutcomeRepository,
)
from trodn_core.storage.sqlite.database import SQLiteDatabase


class Trodn:
    """Public SDK facade for learning, retrieval, and execution recording."""

    def __init__(
        self,
        learning_coordinator: LearningCoordinator | None = None,
        procedure_retriever: ProcedureRetriever | None = None,
        *,
        experience_repository: ExperienceRepository | None = None,
        event_repository: ExecutionEventRepository | None = None,
        outcome_repository: OutcomeRepository | None = None,
        database: SQLiteDatabase | None = None,
    ) -> None:
        recording_repositories = (
            experience_repository,
            event_repository,
            outcome_repository,
        )

        if any(item is not None for item in recording_repositories) and not all(
            item is not None for item in recording_repositories
        ):
            raise ValueError(
                "experience_repository, event_repository, and "
                "outcome_repository must be provided together"
            )

        recording_configured = all(
            item is not None for item in recording_repositories
        )

        if (
            learning_coordinator is None
            and procedure_retriever is None
            and not recording_configured
        ):
            raise ValueError(
                "At least one SDK capability must be configured"
            )

        self.learning_coordinator = learning_coordinator
        self.procedure_retriever = procedure_retriever
        self.experience_repository = experience_repository
        self.event_repository = event_repository
        self.outcome_repository = outcome_repository

        self._database = database
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise TrodnClosedError(
                "This Trodn instance is closed. Create a new instance "
                "to continue."
            )

    async def learn(self, cycle: LearningCycle) -> LearningCycle:
        """Execute a learning cycle using the Core coordinator."""

        self._ensure_open()

        if self.learning_coordinator is None:
            raise TrodnNotConfiguredError(
                "Learning is not configured. Supply the learning "
                "dependencies when creating Trodn."
            )

        return await self.learning_coordinator.run(cycle)

    def retrieve(
        self,
        task_description: str,
        *,
        agent_id: str | None = None,
        task_type: str | None = None,
        context: Mapping[str, Any] | None = None,
        max_results: int = 5,
    ) -> RetrievalResult:
        """Retrieve procedures using the configured Core retriever."""

        self._ensure_open()

        if self.procedure_retriever is None:
            raise TrodnNotConfiguredError(
                "Procedure retrieval is unavailable. Configure an "
                "embedding_provider when creating a local Trodn instance."
            )

        query = RetrievalQuery(
            task_description=task_description,
            agent_id=agent_id,
            task_type=task_type,
            context=dict(context) if context is not None else {},
            max_results=max_results,
        )

        return self.procedure_retriever.retrieve(query)

    def experience(
        self,
        task: str,
        *,
        agent_id: str,
        task_type: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> ExperienceHandle:
        """Start recording an agent execution."""

        self._ensure_open()

        if (
            self.experience_repository is None
            or self.event_repository is None
            or self.outcome_repository is None
        ):
            raise TrodnNotConfiguredError(
                "Experience recording is unavailable. Configure the "
                "recording repositories when creating Trodn."
            )

        experience = Experience(
            agent_id=agent_id,
            task=task,
            task_type=task_type,
            metadata={
                "context": dict(context) if context is not None else {},
            },
        )

        self.experience_repository.save(experience)

        return ExperienceHandle(
            experience=experience,
            experience_repository=self.experience_repository,
            event_repository=self.event_repository,
            outcome_repository=self.outcome_repository,
            procedure_retriever=self.procedure_retriever,
        )

    @classmethod
    def local(
        cls,
        path: str | Path = "trodn.db",
        *,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> "Trodn":
        """Create a locally backed Trodn instance."""

        from trodn.config import TrodnConfig
        from trodn.factory import create_local_trodn

        return create_local_trodn(
            TrodnConfig(
                database_path=path,
                embedding_provider=embedding_provider,
            )
        )

    def close(self) -> None:
        """Release resources owned by this SDK instance."""

        if self._closed:
            return

        self._closed = True

        database = self._database
        self._database = None

        if database is not None:
            database.close()

    def __enter__(self) -> "Trodn":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()