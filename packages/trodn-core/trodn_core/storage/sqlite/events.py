
import json
from contextlib import closing
from datetime import datetime
from collections.abc import Collection

from trodn_core.experience.events import (
    EventType,
    ExecutionEvent,
)
from trodn_core.storage.repositories import ExecutionEventRepository
from trodn_core.storage.sqlite.database import SQLiteDatabase


class SQLiteExecutionEventRepository(ExecutionEventRepository):
    """SQLite implementation of ExecutionEventRepository."""

    def __init__(self, database: SQLiteDatabase) -> None:
        self.database = database

    def save(self, event: ExecutionEvent) -> None:
        """Persist an immutable execution event."""

        with closing(self.database.connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO execution_events (
                    id,
                    experience_id,
                    agent_id,
                    sequence_number,
                    event_type,
                    name,
                    procedure_version_id,
                    occurred_at,
                    input,
                    output,
                    metadata
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    event.experience_id,
                    event.agent_id,
                    event.sequence_number,
                    event.event_type.value,
                    event.name,
                    event.procedure_version_id,
                    event.occurred_at.isoformat(),
                    json.dumps(dict(event.input)),
                    json.dumps(dict(event.output)),
                    json.dumps(dict(event.metadata)),
                ),
            )

    def get(self, event_id: str) -> ExecutionEvent | None:
        with closing(self.database.connect()) as connection:
            row = connection.execute(
                """
                SELECT *
                FROM execution_events
                WHERE id = ?
                """,
                (event_id,),
            ).fetchone()

        return self._to_event(row) if row else None

    def get_by_experience_ids(
        self,
        experience_ids: tuple[str, ...],
    ) -> tuple[ExecutionEvent, ...]:
        if not experience_ids:
            return ()

        placeholders = ", ".join("?" for _ in experience_ids)

        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT *
                FROM execution_events
                WHERE experience_id IN ({placeholders})
                ORDER BY experience_id, sequence_number
                """,
                experience_ids,
            ).fetchall()

        return tuple(self._to_event(row) for row in rows)

    def get_by_name(
        self,
        name: str,
    ) -> tuple[ExecutionEvent, ...]:
        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM execution_events
                WHERE name = ?
                ORDER BY experience_id, sequence_number
                """,
                (name,),
            ).fetchall()

        return tuple(self._to_event(row) for row in rows)

    def get_by_procedure_version_ids(
        self,
        procedure_version_ids: Collection[str],
    ) -> tuple[ExecutionEvent, ...]:
        """Fetch procedure application events for multiple versions."""

        procedure_version_ids = tuple(dict.fromkeys(procedure_version_ids))

        if not procedure_version_ids:
            return ()

        placeholders = ", ".join(
            "?" for _ in procedure_version_ids
        )

        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT *
                FROM execution_events
                WHERE procedure_version_id IN ({placeholders})
                AND name = ?
                ORDER BY procedure_version_id, experience_id, sequence_number
                """,
                (
                    *procedure_version_ids,
                    "procedure_applied",
                ),
            ).fetchall()

        return tuple(self._to_event(row) for row in rows)

    @staticmethod
    def _to_event(row) -> ExecutionEvent:
        return ExecutionEvent(
            id=row["id"],
            experience_id=row["experience_id"],
            agent_id=row["agent_id"],
            sequence_number=row["sequence_number"],
            event_type=EventType(row["event_type"]),
            name=row["name"],
            occurred_at=datetime.fromisoformat(row["occurred_at"]),
            input=json.loads(row["input"]),
            output=json.loads(row["output"]),
            metadata=json.loads(row["metadata"]),
        )
