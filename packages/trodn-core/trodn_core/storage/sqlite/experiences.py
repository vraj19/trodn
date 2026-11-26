
from datetime import datetime
import json

from trodn_core.experience.models import Experience
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.repositories import ExperienceRepository


class SQLiteExperienceRepository(ExperienceRepository):
    """SQLite implementation of ExperienceRepository."""

    def __init__(self, database: SQLiteDatabase) -> None:
        self.database = database

    def save(self, experience: Experience) -> None:
        """Persist a new experience without overwriting existing records."""

        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO experiences (
                    id,
                    agent_id,
                    task,
                    parent_experience_id,
                    root_experience_id,
                    task_type,
                    started_at,
                    completed_at,
                    metadata
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experience.id,
                    experience.agent_id,
                    experience.task,
                    experience.parent_experience_id,
                    experience.root_experience_id,
                    experience.task_type,
                    experience.started_at.isoformat(),
                    (
                        experience.completed_at.isoformat()
                        if experience.completed_at
                        else None
                    ),
                    json.dumps(experience.metadata),
                ),
            )

    def get(self, experience_id: str) -> Experience | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM experiences WHERE id = ?",
                (experience_id,),
            ).fetchone()

        return self._to_experience(row) if row else None

    def get_many(
        self,
        experience_ids: tuple[str, ...],
    ) -> tuple[Experience, ...]:
        if not experience_ids:
            return ()

        placeholders = ", ".join("?" for _ in experience_ids)

        with self.database.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM experiences
                WHERE id IN ({placeholders})
                """,
                experience_ids,
            ).fetchall()

        experiences_by_id = {
            row["id"]: self._to_experience(row)
            for row in rows
        }

        # Preserve caller-requested order.
        return tuple(
            experiences_by_id[experience_id]
            for experience_id in experience_ids
            if experience_id in experiences_by_id
        )
    
    
    def get_eligible_for_learning(self) -> tuple[Experience, ...]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT e.*
                FROM experiences e
                WHERE EXISTS (
                    SELECT 1
                    FROM diagnoses d
                    WHERE d.experience_id = e.id
                )
                AND NOT EXISTS (
                    SELECT 1
                    FROM learning_claims lc
                    WHERE lc.experience_id = e.id
                )
                AND NOT EXISTS (
                    SELECT 1
                    FROM learning_cycle_experiences lce
                    WHERE lce.experience_id = e.id
                    AND lce.processing_status = 'processed'
                )
                ORDER BY e.started_at ASC, e.id ASC
                """
            ).fetchall()

        return tuple(
            self._to_experience(row)
            for row in rows
        )


    @staticmethod
    def _to_experience(row) -> Experience:
        return Experience(
            id=row["id"],
            agent_id=row["agent_id"],
            task=row["task"],
            parent_experience_id=row["parent_experience_id"],
            root_experience_id=row["root_experience_id"],
            task_type=row["task_type"],
            started_at=datetime.fromisoformat(row["started_at"]),
            completed_at=(
                datetime.fromisoformat(row["completed_at"])
                if row["completed_at"]
                else None
            ),
            metadata=json.loads(row["metadata"]),
        )
