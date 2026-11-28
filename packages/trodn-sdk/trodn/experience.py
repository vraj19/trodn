from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Mapping

from trodn_core.experience.events import EventType, ExecutionEvent
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome, OutcomeStatus
from trodn_core.retrieval.models import RetrievalQuery, RetrievedProcedure
from trodn_core.retrieval.retriever import ProcedureRetriever
from trodn_core.storage.repositories import (
    ExecutionEventRepository,
    ExperienceRepository,
    OutcomeRepository,
)
from trodn.delivery import Delivery

class ExperienceHandle:
    """Records and retrieves information for one agent execution."""

    def __init__(
        self,
        experience: Experience,
        experience_repository: ExperienceRepository,
        event_repository: ExecutionEventRepository,
        outcome_repository: OutcomeRepository,
        procedure_retriever: ProcedureRetriever | None = None,
    ) -> None:
        self.experience = experience
        self._experience_repository = experience_repository
        self._event_repository = event_repository
        self._outcome_repository = outcome_repository
        self._procedure_retriever = procedure_retriever
        self._sequence_number = 0
        self._finished = False

    def record_event(
        self,
        name: str,
        *,
        event_type: EventType = EventType.ACTION,
        input: Mapping[str, Any] | None = None,
        output: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ExecutionEvent:
        """Append an immutable event to this experience."""

        self._ensure_open()

        event = ExecutionEvent(
            experience_id=self.experience.id,
            agent_id=self.experience.agent_id,
            sequence_number=self._sequence_number,
            event_type=event_type,
            name=name,
            input=dict(input) if input is not None else {},
            output=dict(output) if output is not None else {},
            metadata=dict(metadata) if metadata is not None else {},
        )

        self._event_repository.save(event)
        self._sequence_number += 1
        return event

    def recall(
        self,
        *,
        context: Mapping[str, Any] | None = None,
        max_results: int = 5,
    ) -> tuple["Delivery", ...]:
        """Retrieve and deliver procedures relevant to this execution."""

        self._ensure_open()

        if self._procedure_retriever is None:
            raise RuntimeError(
                "Procedure retrieval is unavailable: "
                "no procedure_retriever configured"
            )

        experience_context = self.experience.metadata.get("context", {})
        merged_context = dict(experience_context)

        if context is not None:
            merged_context.update(context)

        query = RetrievalQuery(
            task_description=self.experience.task,
            agent_id=self.experience.agent_id,
            task_type=self.experience.task_type,
            context=merged_context,
            max_results=max_results,
        )

        result = self._procedure_retriever.retrieve(query)

        # Local import avoids a circular dependency:
        # Delivery itself references ExperienceHandle.
        from trodn.delivery import Delivery

        return tuple(
            Delivery(
                experience=self,
                procedure_id=item.procedure.id,
                procedure_version_id=item.version.id,
                retrieved_procedure=item,
            )
            for item in result.procedures
        )

    def finish(
        self,
        status: OutcomeStatus,
        *,
        summary: str | None = None,
    ) -> Outcome:
        """Complete the experience and persist its outcome."""

        self._ensure_open()

        completed = replace(
            self.experience,
            completed_at=datetime.now(timezone.utc),
        )

        self._experience_repository.update(completed)

        outcome = Outcome(
            experience_id=completed.id,
            status=status,
            summary=summary,
        )
        self._outcome_repository.save(outcome)

        self.experience = completed
        self._finished = True
        return outcome

    def __enter__(self) -> "ExperienceHandle":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if exc_type is not None and not self._finished:
            self.finish(
                OutcomeStatus.FAILURE,
                summary=str(exc_value) if exc_value is not None else None,
            )

        return False

    def _ensure_open(self) -> None:
        if self._finished:
            raise RuntimeError("This experience has already been finished")