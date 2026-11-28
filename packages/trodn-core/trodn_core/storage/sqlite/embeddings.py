from datetime import datetime
from contextlib import closing

import numpy as np

from trodn_core.retrieval.embeddings import StoredEmbedding
from trodn_core.storage.repositories import EmbeddingRepository
from trodn_core.storage.sqlite.database import SQLiteDatabase


class SQLiteEmbeddingRepository(EmbeddingRepository):
    """SQLite implementation of EmbeddingRepository."""

    def __init__(self, database: SQLiteDatabase) -> None:
        self.database = database

    def save(self, embedding: StoredEmbedding) -> None:
        """Persist an embedding without replacing an existing one."""

        vector = np.asarray(embedding.vector, dtype=np.float32)

        if not np.isfinite(vector).all():
            raise ValueError("Embedding values cannot be represented as float32")

        with closing(self.database.connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO procedure_embeddings (
                    procedure_version_id,
                    vector,
                    dimensions,
                    provider,
                    model,
                    model_version,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    embedding.procedure_version_id,
                    vector.tobytes(),
                    embedding.dimensions,
                    embedding.provider,
                    embedding.model,
                    embedding.model_version,
                    embedding.created_at.isoformat(),
                ),
            )

    def get(
        self,
        procedure_version_id: str,
    ) -> StoredEmbedding | None:
        """Retrieve an embedding by procedure version ID."""

        with closing(self.database.connect()) as connection:
            row = connection.execute(
                """
                SELECT *
                FROM procedure_embeddings
                WHERE procedure_version_id = ?
                """,
                (procedure_version_id,),
            ).fetchone()

        if row is None:
            return None

        return self._to_embedding(row)
    
    def delete(self, procedure_version_id: str) -> None:
        """Delete an embedding explicitly."""

        with closing(self.database.connect()) as connection, connection:
            connection.execute(
                """
                DELETE FROM procedure_embeddings
                WHERE procedure_version_id = ?
                """,
                (procedure_version_id,),
            )

    def get_all(self) -> tuple[StoredEmbedding, ...]:
        """Retrieve all persisted procedure embeddings."""

        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM procedure_embeddings
                ORDER BY procedure_version_id
                """
            ).fetchall()

        return tuple(self._to_embedding(row) for row in rows)


    @staticmethod
    def _to_embedding(row) -> StoredEmbedding:
        dimensions = row["dimensions"]
        vector_blob = row["vector"]
        procedure_version_id = row["procedure_version_id"]

        expected_bytes = dimensions * np.dtype(np.float32).itemsize

        if len(vector_blob) != expected_bytes:
            raise ValueError(
                f"Corrupt embedding for procedure version "
                f"{procedure_version_id}: unexpected vector size"
            )

        vector_array = np.frombuffer(
            vector_blob,
            dtype=np.float32,
        )

        if not np.isfinite(vector_array).all():
            raise ValueError(
                f"Corrupt embedding for procedure version "
                f"{procedure_version_id}: non-finite values"
            )

        return StoredEmbedding(
            procedure_version_id=procedure_version_id,
            vector=tuple(float(value) for value in vector_array),
            provider=row["provider"],
            model=row["model"],
            model_version=row["model_version"],
            dimensions=dimensions,
            created_at=datetime.fromisoformat(row["created_at"]),
        )