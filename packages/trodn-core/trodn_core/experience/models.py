
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class Experience:
    """
    Represents one complete task execution by an agent.

    Experiences can form a recursive hierarchy:
    parent -> child -> grandchild.
    """

    agent_id: str
    task: str

    id: str = field(default_factory=lambda: str(uuid4()))

    parent_experience_id: str | None = None
    root_experience_id: str | None = None

    task_type: str | None = None

    started_at: datetime = field(default_factory=utc_now)
    completed_at: datetime | None = None

    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.agent_id.strip():
            raise ValueError("agent_id must not be empty")

        if not self.task.strip():
            raise ValueError("task must not be empty")

        if (
            not isinstance(self.started_at, datetime)
            or self.started_at.tzinfo is None
            or self.started_at.utcoffset() is None
        ):
            raise ValueError("started_at must be timezone-aware")

        if self.completed_at is not None and (
            not isinstance(self.completed_at, datetime)
            or self.completed_at.tzinfo is None
            or self.completed_at.utcoffset() is None
        ):
            raise ValueError("completed_at must be timezone-aware")

        if self.root_experience_id is None:
            object.__setattr__(
                self, "root_experience_id", self.id
            )

        if self.parent_experience_id == self.id:
            raise ValueError(
                "An experience cannot be its own parent"
            )

        if (
            self.completed_at is not None
            and self.completed_at < self.started_at
        ):
            raise ValueError(
                "completed_at cannot be earlier than started_at"
            )

        object.__setattr__(
            self, "metadata", dict(self.metadata)
        )

    @property
    def is_root(self) -> bool:
        return self.parent_experience_id is None
