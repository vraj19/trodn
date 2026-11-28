
import json
from datetime import datetime
from contextlib import closing
from collections.abc import Collection
from trodn_core.diagnosis.models import (
    Diagnosis,
    Finding,
    FindingSource,
    FindingType,
)
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.repositories import DiagnosisRepository


class SQLiteDiagnosisRepository(DiagnosisRepository):
    """SQLite implementation of DiagnosisRepository."""

    def __init__(self, database: SQLiteDatabase) -> None:
        self.database = database

    def save(self, diagnosis: Diagnosis) -> None:
        """Persist a diagnosis and its findings atomically."""

        with closing(self.database.connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO diagnoses (
                    id,
                    experience_id,
                    summary,
                    evaluator,
                    created_at,
                    metadata
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    diagnosis.id,
                    diagnosis.experience_id,
                    diagnosis.summary,
                    diagnosis.evaluator,
                    diagnosis.created_at.isoformat(),
                    json.dumps(diagnosis.metadata),
                ),
            )

            connection.executemany(
                """
                INSERT INTO findings (
                    id,
                    diagnosis_id,
                    position,
                    finding_type,
                    description,
                    code,
                    source,
                    confidence,
                    evidence_event_ids
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        finding.id,
                        diagnosis.id,
                        position,
                        finding.finding_type.value,
                        finding.description,
                        finding.code,
                        finding.source.value,
                        finding.confidence,
                        json.dumps(finding.evidence_event_ids),
                    )
                    for position, finding in enumerate(diagnosis.findings)
                ],
            )

    def get(self, diagnosis_id: str) -> Diagnosis | None:
        with closing(self.database.connect()) as connection:
            row = connection.execute(
                """
                SELECT *
                FROM diagnoses
                WHERE id = ?
                """,
                (diagnosis_id,),
            ).fetchone()

            if row is None:
                return None

            finding_rows = connection.execute(
                """
                SELECT *
                FROM findings
                WHERE diagnosis_id = ?
                ORDER BY position
                """,
                (diagnosis_id,),
            ).fetchall()

        return self._to_diagnosis(row, finding_rows)

    def get_by_experience_ids(
        self,
        experience_ids: tuple[str, ...],
    ) -> tuple[Diagnosis, ...]:
        if not experience_ids:
            return ()

        placeholders = ", ".join("?" for _ in experience_ids)

        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT *
                FROM diagnoses
                WHERE experience_id IN ({placeholders})
                ORDER BY created_at, id
                """,
                experience_ids,
            ).fetchall()

            if not rows:
                return ()

            diagnosis_ids = tuple(row["id"] for row in rows)
            finding_placeholders = ", ".join(
                "?" for _ in diagnosis_ids
            )

            finding_rows = connection.execute(
                f"""
                SELECT *
                FROM findings
                WHERE diagnosis_id IN ({finding_placeholders})
                ORDER BY diagnosis_id, position
                """,
                diagnosis_ids,
            ).fetchall()

        findings_by_diagnosis: dict[str, list] = {}

        for finding_row in finding_rows:
            findings_by_diagnosis.setdefault(
                finding_row["diagnosis_id"], []
            ).append(finding_row)

        return tuple(
            self._to_diagnosis(
                row,
                findings_by_diagnosis.get(row["id"], []),
            )
            for row in rows
        )

    def get_by_finding_ids(
        self,
        finding_ids: Collection[str],
    ) -> tuple[Diagnosis, ...]:
        """Return diagnoses containing any of the supplied finding IDs."""

        finding_ids = tuple(dict.fromkeys(finding_ids))

        if not finding_ids:
            return ()

        placeholders = ", ".join("?" for _ in finding_ids)

        with closing(self.database.connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT DISTINCT d.*
                FROM diagnoses d
                INNER JOIN findings f
                    ON f.diagnosis_id = d.id
                WHERE f.id IN ({placeholders})
                ORDER BY d.created_at, d.id
                """,
                finding_ids,
            ).fetchall()

            if not rows:
                return ()

            diagnosis_ids = tuple(row["id"] for row in rows)
            diagnosis_placeholders = ", ".join(
                "?" for _ in diagnosis_ids
            )

            finding_rows = connection.execute(
                f"""
                SELECT *
                FROM findings
                WHERE diagnosis_id IN ({diagnosis_placeholders})
                ORDER BY diagnosis_id, position
                """,
                diagnosis_ids,
            ).fetchall()

        findings_by_diagnosis: dict[str, list] = {}

        for finding_row in finding_rows:
            findings_by_diagnosis.setdefault(
                finding_row["diagnosis_id"], []
            ).append(finding_row)

        return tuple(
            self._to_diagnosis(
                row,
                findings_by_diagnosis.get(row["id"], []),
            )
            for row in rows
        )
    @staticmethod
    def _to_diagnosis(row, finding_rows) -> Diagnosis:
        findings = tuple(
            Finding(
                id=finding_row["id"],
                finding_type=FindingType(finding_row["finding_type"]),
                description=finding_row["description"],
                code=finding_row["code"],
                source=FindingSource(finding_row["source"]),
                evidence_event_ids=tuple(
                    json.loads(finding_row["evidence_event_ids"])
                ),
                confidence=finding_row["confidence"],
            )
            for finding_row in finding_rows
        )

        return Diagnosis(
            id=row["id"],
            experience_id=row["experience_id"],
            summary=row["summary"],
            findings=findings,
            evaluator=row["evaluator"],
            created_at=datetime.fromisoformat(row["created_at"]),
            metadata=json.loads(row["metadata"]),
        )
