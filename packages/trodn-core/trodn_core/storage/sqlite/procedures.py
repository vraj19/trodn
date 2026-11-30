import json
import re
from datetime import datetime
from contextlib import closing
from trodn_core.procedures.models import (
    Procedure,
    ProcedureOrigin,
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)
from trodn_core.retrieval.text import build_procedure_text
from trodn_core.storage.repositories import ProcedureRepository
from trodn_core.storage.sqlite.database import SQLiteDatabase

class SQLiteProcedureRepository(ProcedureRepository):
    """SQLite implementation of ProcedureRepository."""

    def __init__(
        self,
        database: SQLiteDatabase,
    ) -> None:
        self.database = database


    def save(self, procedure: Procedure) -> None:
        """Insert a new procedure."""

        with closing(self.database.connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO procedures (
                    id,
                    name,
                    description,
                    origin,
                    current_version,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    procedure.id,
                    procedure.name,
                    procedure.description,
                    procedure.origin.value,
                    procedure.current_version,
                    procedure.created_at.isoformat(),
                ),
            )

    def update(self, procedure: Procedure) -> None:
        """Update an existing procedure."""

        with closing(self.database.connect()) as connection, connection:
            cursor = connection.execute(
                """
                UPDATE procedures
                SET name = ?,
                    description = ?,
                    origin = ?,
                    current_version = ?
                WHERE id = ?
                """,
                (
                    procedure.name,
                    procedure.description,
                    procedure.origin.value,
                    procedure.current_version,
                    procedure.id,
                ),
            )

            if cursor.rowcount == 0:
                raise ValueError(
                    f"Procedure not found: {procedure.id}"
                )

    def update_version(self, version: ProcedureVersion) -> None:
        """Update an existing procedure version."""

        with closing(self.database.connect()) as connection, connection:
            cursor = connection.execute(
                """
                UPDATE procedure_versions
                SET status = ?
                WHERE id = ?
                """,
                (version.status.value, version.id),
            )

            if cursor.rowcount == 0:
                raise ValueError(
                    f"Procedure version not found: {version.id}"
                )

    def get(self, procedure_id: str) -> Procedure | None:
        with closing(self.database.connect()) as connection:
            row = connection.execute(
                """
                SELECT *
                FROM procedures
                WHERE id = ?
                """,
                (procedure_id,),
            ).fetchone()

        if row is None:
            return None

        return self._to_procedure(row)

    def get_version(
        self,
        version_id: str,
    ) -> ProcedureVersion | None:
        with closing(self.database.connect()) as connection:
            row = connection.execute(
                """
                SELECT *
                FROM procedure_versions
                WHERE id = ?
                """,
                (version_id,),
            ).fetchone()

            if row is None:
                return None

            steps = connection.execute(
                """
                SELECT *
                FROM procedure_steps
                WHERE procedure_version_id = ?
                ORDER BY position
                """,
                (version_id,),
            ).fetchall()

        return self._to_version(row, steps)

    def get_versions(
        self,
        procedure_id: str,
    ) -> tuple[ProcedureVersion, ...]:
        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM procedure_versions
                WHERE procedure_id = ?
                ORDER BY version
                """,
                (procedure_id,),
            ).fetchall()

            if not rows:
                return ()

            version_ids = tuple(row["id"] for row in rows)
            placeholders = ", ".join("?" for _ in version_ids)

            step_rows = connection.execute(
                f"""
                SELECT *
                FROM procedure_steps
                WHERE procedure_version_id IN ({placeholders})
                ORDER BY procedure_version_id, position
                """,
                version_ids,
            ).fetchall()

        steps_by_version: dict[str, list] = {}

        for step_row in step_rows:
            steps_by_version.setdefault(
                step_row["procedure_version_id"], []
            ).append(step_row)

        return tuple(
            self._to_version(
                row,
                steps_by_version.get(row["id"], []),
            )
            for row in rows
        )
    def get_versions_by_status(
        self,
        status: ProcedureVersionStatus,
    ) -> tuple[ProcedureVersion, ...]:
        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM procedure_versions
                WHERE status = ?
                ORDER BY procedure_id, version
                """,
                (status.value,),
            ).fetchall()

            results = []

            for row in rows:
                step_rows = connection.execute(
                    """
                    SELECT *
                    FROM procedure_steps
                    WHERE procedure_version_id = ?
                    ORDER BY position
                    """,
                    (row["id"],),
                ).fetchall()

                results.append(
                    self._to_version(row, step_rows)
                )

        return tuple(results)


    def get_all(self) -> tuple[Procedure, ...]:
        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM procedures ORDER BY created_at, id"
            ).fetchall()

        return tuple(self._to_procedure(row) for row in rows)


    def search(
        self,
        query: str,
        limit: int,
        statuses: tuple[ProcedureVersionStatus, ...] = (
            ProcedureVersionStatus.VALIDATED,
        ),
    ) -> tuple[ProcedureVersion, ...]:
        """Search procedure versions using SQLite FTS5 and BM25."""

        if not query.strip():
            return ()

        if limit < 1:
            raise ValueError("limit must be >= 1")

        if not statuses:
            return ()

        terms = re.findall(r"\w+", query, flags=re.UNICODE)

        if not terms:
            return ()

        fts_query = " OR ".join(f'"{term}"' for term in terms)
        status_placeholders = ", ".join("?" for _ in statuses)

        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT procedure_versions.*
                FROM procedure_search
                JOIN procedure_versions
                    ON procedure_versions.id =
                    procedure_search.procedure_version_id
                WHERE procedure_search MATCH ?
                AND procedure_versions.status IN ({status_placeholders})
                ORDER BY bm25(procedure_search)
                LIMIT ?
                """,
                (
                    fts_query,
                    *(status.value for status in statuses),
                    limit,
                ),
            ).fetchall()

            if not rows:
                return ()

            version_ids = tuple(row["id"] for row in rows)
            placeholders = ", ".join("?" for _ in version_ids)

            step_rows = connection.execute(
                f"""
                SELECT *
                FROM procedure_steps
                WHERE procedure_version_id IN ({placeholders})
                ORDER BY procedure_version_id, position
                """,
                version_ids,
            ).fetchall()

        steps_by_version: dict[str, list] = {}

        for step_row in step_rows:
            steps_by_version.setdefault(
                step_row["procedure_version_id"], []
            ).append(step_row)

        return tuple(
            self._to_version(
                row,
                steps_by_version.get(row["id"], []),
            )
            for row in rows
        )

    
    def save_version(self, version: ProcedureVersion) -> None:
        """Save a procedure version, its steps, and keyword search content."""

        procedure = self.get(version.procedure_id)

        if procedure is None:
            raise ValueError(
                f"Procedure not found: {version.procedure_id}"
            )

        search_content = build_procedure_text(procedure, version)

        with closing(self.database.connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO procedure_versions (
                    id, procedure_id, version, status, created_at,
                    applicability, preconditions, expected_outcomes,
                    constraints_json, warnings, source_finding_ids,
                    source_experience_id, metadata
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version.id,
                    version.procedure_id,
                    version.version,
                    version.status.value,
                    version.created_at.isoformat(),
                    json.dumps(version.applicability),
                    json.dumps(version.preconditions),
                    json.dumps(version.expected_outcomes),
                    json.dumps(version.constraints),
                    json.dumps(version.warnings),
                    json.dumps(version.source_finding_ids),
                    version.source_experience_id,
                    json.dumps(version.metadata),
                ),
            )

            connection.executemany(
                """
                INSERT INTO procedure_steps (
                    id, procedure_version_id, position,
                    instruction, condition, expected_result, metadata
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        step.id,
                        version.id,
                        position,
                        step.instruction,
                        step.condition,
                        step.expected_result,
                        json.dumps(step.metadata),
                    )
                    for position, step in enumerate(version.steps)
                ],
            )

            connection.execute(
                """
                INSERT INTO procedure_search (
                    procedure_version_id,
                    procedure_id,
                    content
                )
                VALUES (?, ?, ?)
                """,
                (version.id, version.procedure_id, search_content),
            )


    @staticmethod
    def _to_procedure(row) -> Procedure:
        return Procedure(
            id=row["id"],
            name=row["name"],
            description=row["description"],
            origin=ProcedureOrigin(row["origin"]),
            current_version=row["current_version"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    @staticmethod
    def _to_version(row, step_rows) -> ProcedureVersion:
        steps = tuple(
            ProcedureStep(
                id=step_row["id"],
                instruction=step_row["instruction"],
                condition=step_row["condition"],
                expected_result=step_row["expected_result"],
                metadata=json.loads(step_row["metadata"]),
            )
            for step_row in step_rows
        )

        return ProcedureVersion(
            id=row["id"],
            procedure_id=row["procedure_id"],
            version=row["version"],
            status=ProcedureVersionStatus(row["status"]),
            steps=steps,
            applicability=tuple(json.loads(row["applicability"])),
            preconditions=tuple(json.loads(row["preconditions"])),
            expected_outcomes=tuple(
                json.loads(row["expected_outcomes"])
            ),
            constraints=tuple(json.loads(row["constraints_json"])),
            warnings=tuple(json.loads(row["warnings"])),
            source_finding_ids=tuple(
                json.loads(row["source_finding_ids"])
            ),
            source_experience_id=row["source_experience_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            metadata=json.loads(row["metadata"]),
        )
