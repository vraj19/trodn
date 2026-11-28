from contextlib import closing
from trodn_core.learning.models import LearningExperienceStatus
from trodn_core.storage.repositories import LearningCycleExperienceRepository
from trodn_core.storage.sqlite.database import SQLiteDatabase


class SQLiteLearningCycleExperienceRepository(
    LearningCycleExperienceRepository
):
    def __init__(self, database: SQLiteDatabase) -> None:
        self.database = database

    def record(
        self,
        learning_cycle_id: str,
        experience_ids: tuple[str, ...],
    ) -> None:
        if (
            not isinstance(learning_cycle_id, str)
            or not learning_cycle_id.strip()
        ):
            raise ValueError(
                "learning_cycle_id must be a non-empty string"
            )

        if any(
            not isinstance(experience_id, str)
            or not experience_id.strip()
            for experience_id in experience_ids
        ):
            raise ValueError(
                "experience_ids must contain non-empty strings"
            )

        with closing(self.database.connect()) as connection, connection:
            connection.executemany(
                """
                INSERT INTO learning_cycle_experiences (
                    learning_cycle_id,
                    experience_id,
                    processing_status
                )
                VALUES (?, ?, ?)
                ON CONFLICT(learning_cycle_id, experience_id) DO NOTHING
                """,
                [
                    (
                        learning_cycle_id,
                        experience_id,
                        LearningExperienceStatus.DISCOVERED.value,
                    )
                    for experience_id in experience_ids
                ],
            )

    def update_status(
        self,
        learning_cycle_id: str,
        experience_id: str,
        status: LearningExperienceStatus,
    ) -> None:
        if (
            not isinstance(learning_cycle_id, str)
            or not learning_cycle_id.strip()
        ):
            raise ValueError(
                "learning_cycle_id must be a non-empty string"
            )

        if (
            not isinstance(experience_id, str)
            or not experience_id.strip()
        ):
            raise ValueError(
                "experience_id must be a non-empty string"
            )

        if not isinstance(status, LearningExperienceStatus):
            raise ValueError(
                "status must be a LearningExperienceStatus"
            )

        with closing(self.database.connect()) as connection, connection:
            cursor = connection.execute(
                """
                UPDATE learning_cycle_experiences
                SET processing_status = ?
                WHERE learning_cycle_id = ?
                  AND experience_id = ?
                """,
                (
                    status.value,
                    learning_cycle_id,
                    experience_id,
                ),
            )

            if cursor.rowcount == 0:
                raise ValueError(
                    "Learning cycle experience not found: "
                    f"{learning_cycle_id}/{experience_id}"
                )

    def get_processed_experience_ids(self) -> tuple[str, ...]:
        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                """
                SELECT DISTINCT experience_id
                FROM learning_cycle_experiences
                WHERE processing_status = ?
                ORDER BY experience_id
                """,
                (LearningExperienceStatus.PROCESSED.value,),
            ).fetchall()

        return tuple(row["experience_id"] for row in rows)
