

from contextlib import closing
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

        if not isinstance(experience_ids, tuple):
            raise ValueError("experience_ids must be a tuple")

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

        if len(experience_ids) != len(set(experience_ids)):
            raise ValueError("experience_ids must not contain duplicates")

        claimed_ids = []

        with closing(self.database.connect()) as connection, connection:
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

        with closing(self.database.connect()) as connection, connection:
            connection.execute(
                """
                DELETE FROM learning_claims
                WHERE learning_cycle_id = ?
                """,
                (learning_cycle_id,),
            )

    def is_claimed(self, experience_id: str) -> bool:
        if not isinstance(experience_id, str) or not experience_id.strip():
            raise ValueError("experience_id must be a non-empty string")

        with closing(self.database.connect()) as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM learning_claims
                WHERE experience_id = ?
                """,
                (experience_id,),
            ).fetchone()

        return row is not None
