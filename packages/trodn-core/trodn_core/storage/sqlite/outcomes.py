
import json
from datetime import datetime

from trodn_core.experience.outcomes import (
    Outcome,
    OutcomeStatus,
)
from trodn_core.storage.repositories import OutcomeRepository
from trodn_core.storage.sqlite.database import SQLiteDatabase


class SQLiteOutcomeRepository(OutcomeRepository):
    """SQLite implementation of OutcomeRepository."""

    def __init__(self, database: SQLiteDatabase) -> None:
        self.database = database

    def save(self, outcome: Outcome) -> None:
        """Insert or replace the canonical outcome for an experience."""

        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO outcomes (
                    experience_id,
                    status,
                    summary,
                    evaluated_at,
                    evaluator,
                    evidence_event_ids,
                    metrics,
                    metadata
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experience_id) DO UPDATE SET
                    status = excluded.status,
                    summary = excluded.summary,
                    evaluated_at = excluded.evaluated_at,
                    evaluator = excluded.evaluator,
                    evidence_event_ids = excluded.evidence_event_ids,
                    metrics = excluded.metrics,
                    metadata = excluded.metadata
                """,
                (
                    outcome.experience_id,
                    outcome.status.value,
                    outcome.summary,
                    outcome.evaluated_at.isoformat(),
                    outcome.evaluator,
                    json.dumps(outcome.evidence_event_ids),
                    json.dumps(dict(outcome.metrics)),
                    json.dumps(dict(outcome.metadata)),
                ),
            )

    def get_by_experience_id(
        self,
        experience_id: str,
    ) -> Outcome | None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM outcomes
                WHERE experience_id = ?
                """,
                (experience_id,),
            ).fetchone()

        return self._to_outcome(row) if row else None

    @staticmethod
    def _to_outcome(row) -> Outcome:
        return Outcome(
            experience_id=row["experience_id"],
            status=OutcomeStatus(row["status"]),
            summary=row["summary"],
            evaluated_at=datetime.fromisoformat(
                row["evaluated_at"]
            ),
            evaluator=row["evaluator"],
            evidence_event_ids=tuple(
                json.loads(row["evidence_event_ids"])
            ),
            metrics=json.loads(row["metrics"]),
            metadata=json.loads(row["metadata"]),
        )
