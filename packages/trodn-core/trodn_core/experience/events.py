
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping
from uuid import uuid4


class EventType(str, Enum):
    ACTION = "action"
    DECISION = "decision"
    TOOL_CALL = "tool_call"
    OBSERVATION = "observation"
    REASONING_SUMMARY = "reasoning_summary"
    ERROR = "error"

    # Multi-agent orchestration events
    DELEGATION = "delegation"
    HANDOFF = "handoff"
    COORDINATION = "coordination"


@dataclass(frozen=True, slots=True)
class ExecutionEvent:
    """
    Represents an observable event during an agent execution.

    Events are immutable and ordered within an experience.
    """

    experience_id: str
    agent_id: str
    sequence_number: int
    event_type: EventType
    name: str

    id: str = field(default_factory=lambda: str(uuid4()))

    occurred_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    input: Mapping[str, Any] = field(default_factory=dict)
    output: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.experience_id.strip():
            raise ValueError("experience_id must not be empty")

        if not self.agent_id.strip():
            raise ValueError("agent_id must not be empty")

        if self.sequence_number < 0:
            raise ValueError(
                "sequence_number must be zero or greater"
            )

        if not self.name.strip():
            raise ValueError("event name must not be empty")

        if (
            not isinstance(self.occurred_at, datetime)
            or self.occurred_at.tzinfo is None
            or self.occurred_at.utcoffset() is None
        ):
            raise ValueError("occurred_at must be timezone-aware")

        # Prevent modification of event payload mappings.
        for attribute in ("input", "output", "metadata"):
            object.__setattr__(
                self,
                attribute,
                MappingProxyType(
                    dict(getattr(self, attribute))
                )
            )
