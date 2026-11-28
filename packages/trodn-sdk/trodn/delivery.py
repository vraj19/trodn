from __future__ import annotations
from enum import Enum
from uuid import uuid4

from trodn_core.experience.events import (
    PROCEDURE_APPLIED_EVENT_NAME,
    EventType,
)
from trodn_core.retrieval.models import RetrievedProcedure

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trodn.experience import ExperienceHandle


class DeliveryStatus(str, Enum):
    DELIVERED = "delivered"
    USED = "used"
    WITHHELD = "withheld"


class Delivery:
    """Tracks delivery and application of one retrieved procedure."""

    def __init__(
        self,
        experience: ExperienceHandle,
        *,
        procedure_id: str,
        procedure_version_id: str,
        retrieved_procedure: RetrievedProcedure | None = None,
    ) -> None:
        if not procedure_id.strip():
            raise ValueError("procedure_id cannot be empty")

        if not procedure_version_id.strip():
            raise ValueError("procedure_version_id cannot be empty")

        self.id = str(uuid4())
        self.experience = experience
        self.procedure_id = procedure_id
        self.procedure_version_id = procedure_version_id
        self.retrieved_procedure = retrieved_procedure
        self.status = DeliveryStatus.DELIVERED

        self.experience.record_event(
            "procedure_delivered",
            event_type=EventType.OBSERVATION,
            input={
                "delivery_id": self.id,
                "procedure_id": self.procedure_id,
                "procedure_version_id": self.procedure_version_id,
            },
        )

    def mark_used(self) -> None:
        """Record that the agent followed the delivered procedure."""

        self._ensure_pending()

        self.experience.record_event(
            PROCEDURE_APPLIED_EVENT_NAME,
            event_type=EventType.OBSERVATION,
            input={
                "delivery_id": self.id,
                "procedure_id": self.procedure_id,
                "procedure_version_id": self.procedure_version_id,
                "followed": True,
            },
        )

        self.status = DeliveryStatus.USED

    def mark_withheld(self) -> None:
        """Record that the agent deliberately did not follow the procedure."""

        self._ensure_pending()

        self.experience.record_event(
            "procedure_withheld",
            event_type=EventType.OBSERVATION,
            input={
                "delivery_id": self.id,
                "procedure_id": self.procedure_id,
                "procedure_version_id": self.procedure_version_id,
            },
        )

        self.status = DeliveryStatus.WITHHELD

    def _ensure_pending(self) -> None:
        if self.status != DeliveryStatus.DELIVERED:
            raise RuntimeError(
                f"Delivery has already been decided: {self.status.value}"
            )