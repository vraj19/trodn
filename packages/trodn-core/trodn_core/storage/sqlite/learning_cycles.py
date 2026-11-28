
import json
import sqlite3
from datetime import datetime
from contextlib import closing
from trodn_core.learning.models import (
    LearningCycle,
    LearningCycleMetrics,
    LearningCycleStatus,
    LearningTrigger,
)
from trodn_core.storage.repositories import LearningCycleRepository
from trodn_core.storage.sqlite.database import SQLiteDatabase


class SQLiteLearningCycleRepository(LearningCycleRepository):
    """SQLite implementation of LearningCycleRepository."""

    def __init__(self, database: SQLiteDatabase) -> None:
        self.database = database

    def save(self, cycle: LearningCycle) -> None:
        with closing(self.database.connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO learning_cycles (
                    id,
                    status,
                    trigger,
                    started_at,
                    completed_at,
                    experience_ids,
                    diagnosis_ids,
                    candidate_procedure_ids,
                    metrics,
                    scope_key,
                    metadata
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._serialize(cycle),
            )

    def get(self, cycle_id: str) -> LearningCycle | None:
        with closing(self.database.connect()) as connection:
            row = connection.execute(
                """
                SELECT *
                FROM learning_cycles
                WHERE id = ?
                """,
                (cycle_id,),
            ).fetchone()

        return self._to_cycle(row) if row is not None else None

    def update(self, cycle: LearningCycle) -> None:
        with closing(self.database.connect()) as connection, connection:
            cursor = connection.execute(
                """
                UPDATE learning_cycles
                SET
                    status = ?,
                    started_at = ?,
                    completed_at = ?,
                    experience_ids = ?,
                    diagnosis_ids = ?,
                    candidate_procedure_ids = ?,
                    metrics = ?,
                    scope_key = ?,
                    metadata = ?
                WHERE id = ?
                """,
                (
                    cycle.status.value,
                    self._datetime_to_string(cycle.started_at),
                    self._datetime_to_string(cycle.completed_at),
                    json.dumps(cycle.experience_ids),
                    json.dumps(cycle.diagnosis_ids),
                    json.dumps(cycle.candidate_procedure_ids),
                    json.dumps(self._metrics_to_dict(cycle.metrics)),
                    cycle.scope_key,
                    json.dumps(cycle.metadata),
                    cycle.id,
                ),
            )

            if cursor.rowcount == 0:
                raise ValueError(
                    f"Learning cycle not found: {cycle.id}"
                )

    @staticmethod
    def _serialize(cycle: LearningCycle) -> tuple:
        return (
            cycle.id,
            cycle.status.value,
            cycle.trigger.value,
            SQLiteLearningCycleRepository._datetime_to_string(
                cycle.started_at
            ),
            SQLiteLearningCycleRepository._datetime_to_string(
                cycle.completed_at
            ),
            json.dumps(cycle.experience_ids),
            json.dumps(cycle.diagnosis_ids),
            json.dumps(cycle.candidate_procedure_ids),
            json.dumps(
                SQLiteLearningCycleRepository._metrics_to_dict(
                    cycle.metrics
                )
            ),
            cycle.scope_key,
            json.dumps(cycle.metadata),
        )

    @staticmethod
    def _datetime_to_string(
        value: datetime | None,
    ) -> str | None:
        return value.isoformat() if value is not None else None

    @staticmethod
    def _metrics_to_dict(
        metrics: LearningCycleMetrics,
    ) -> dict[str, int | float]:
        return {
            "experiences_discovered": metrics.experiences_discovered,
            "experiences_claimed": metrics.experiences_claimed,
            "diagnoses_processed": metrics.diagnoses_processed,
            "findings_processed": metrics.findings_processed,
            "procedures_extracted": metrics.procedures_extracted,
            "procedures_matched": metrics.procedures_matched,
            "versions_validated": metrics.versions_validated,
        }

    @staticmethod
    def _to_cycle(row: sqlite3.Row) -> LearningCycle:
        metrics = json.loads(row["metrics"])

        return LearningCycle(
            id=row["id"],
            status=LearningCycleStatus(row["status"]),
            trigger=LearningTrigger(row["trigger"]),
            started_at=(
                datetime.fromisoformat(row["started_at"])
                if row["started_at"] is not None
                else None
            ),
            completed_at=(
                datetime.fromisoformat(row["completed_at"])
                if row["completed_at"] is not None
                else None
            ),
            experience_ids=tuple(
                json.loads(row["experience_ids"])
            ),
            diagnosis_ids=tuple(
                json.loads(row["diagnosis_ids"])
            ),
            candidate_procedure_ids=tuple(
                json.loads(row["candidate_procedure_ids"])
            ),
            metrics=LearningCycleMetrics(**metrics),
            scope_key=row["scope_key"],
            metadata=json.loads(row["metadata"]),
        )
