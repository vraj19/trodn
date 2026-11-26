
from trodn_core.storage.repositories import LearningClaimRepository
from trodn_core.storage.sqlite.database import SQLiteDatabase


class SQLiteLearningClaimRepository(LearningClaimRepository):
    """SQLite implementation of LearningClaimRepository."""

    def __init__(self, database: SQLiteDatabase) -> None:
        self.database = database

    def claim(
        self,
        experience_ids: tuple[str, ...],
        learning_cycle_id: str,
    ) -> tuple[str, ...]:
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

        claimed_ids = []

        with self.database.connect() as connection:
            for experience_id in experience_ids:
                cursor = connection.execute(
                    """
                    INSERT INTO learning_claims (
                        experience_id,
                        learning_cycle_id
                    )
                    VALUES (?, ?)
                    ON CONFLICT(experience_id) DO NOTHING
                    """,
                    (experience_id, learning_cycle_id),
                )

                if cursor.rowcount == 1:
                    claimed_ids.append(experience_id)

        return tuple(claimed_ids)

    def release(self, learning_cycle_id: str) -> None:
        if (
            not isinstance(learning_cycle_id, str)
            or not learning_cycle_id.strip()
        ):
            raise ValueError(
                "learning_cycle_id must be a non-empty string"
            )

        with self.database.connect() as connection:
            connection.execute(
                """
                DELETE FROM learning_claims
                WHERE learning_cycle_id = ?
                """,
                (learning_cycle_id,),
            )
