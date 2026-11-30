
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote


VALID_RELIABILITY_OUTCOMES = {
    "success",
    "failure",
    "partial_success",
}


def _json_value(value, default):
    if value is None:
        return default

    if isinstance(value, (dict, list)):
        return value

    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def connect_database(database_path: str | Path) -> sqlite3.Connection:
    """Open the existing Trodn database in read-only mode."""

    path = Path(database_path).expanduser().resolve()
    uri = f"file:{quote(str(path))}?mode=ro"

    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def get_overview(database_path: str | Path) -> dict:
    """Return aggregate statistics for the Procedure Library."""

    with connect_database(database_path) as connection:
        procedures = connection.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN origin = 'learned' THEN 1 ELSE 0 END)
                    AS learned,
                SUM(CASE WHEN origin = 'authored' THEN 1 ELSE 0 END)
                    AS authored
            FROM procedures
            """
        ).fetchone()

        statuses = connection.execute(
            """
            SELECT
                latest.status AS status,
                COUNT(*) AS count
            FROM procedures p
            JOIN procedure_versions latest
                ON latest.id = (
                    SELECT pv.id
                    FROM procedure_versions pv
                    WHERE pv.procedure_id = p.id
                    ORDER BY pv.version DESC
                    LIMIT 1
                )
            GROUP BY latest.status
            """
        ).fetchall()

        experience_count = connection.execute(
            "SELECT COUNT(*) FROM experiences"
        ).fetchone()[0]

        application_count = connection.execute(
            """
            SELECT COUNT(DISTINCT experience_id)
            FROM execution_events
            WHERE name = 'procedure_applied'
            """
        ).fetchone()[0]

    status_counts = {
        row["status"]: row["count"]
        for row in statuses
    }

    return {
        "total_procedures": procedures["total"] or 0,
        "learned_procedures": procedures["learned"] or 0,
        "authored_procedures": procedures["authored"] or 0,
        "validated_procedures": status_counts.get("validated", 0),
        "draft_procedures": status_counts.get("draft", 0),
        "under_validation_procedures": status_counts.get(
            "under_validation", 0
        ),
        "deprecated_procedures": status_counts.get("deprecated", 0),
        "total_experiences": experience_count,
        "experiences_with_applications": application_count,
    }


def list_procedures(
    database_path: str | Path,
    *,
    query: str | None = None,
    status: str | None = None,
    origin: str | None = None,
) -> list[dict]:
    """Return procedures with their latest version information."""

    sql = """
        SELECT
            p.id,
            p.name,
            p.description,
            p.origin,
            p.current_version,
            p.created_at,
            latest.version AS latest_version,
            latest.status AS latest_status
        FROM procedures p
        LEFT JOIN procedure_versions latest
            ON latest.id = (
                SELECT pv.id
                FROM procedure_versions pv
                WHERE pv.procedure_id = p.id
                ORDER BY pv.version DESC
                LIMIT 1
            )
        WHERE 1 = 1
    """

    params: list[str] = []

    if query and query.strip():
        sql += """
            AND (
                p.name LIKE ?
                OR p.description LIKE ?
            )
        """
        search = f"%{query.strip()}%"
        params.extend([search, search])

    if status:
        sql += " AND latest.status = ?"
        params.append(status)

    if origin:
        sql += " AND p.origin = ?"
        params.append(origin)

    sql += " ORDER BY p.created_at DESC, p.id"

    with connect_database(database_path) as connection:
        rows = connection.execute(sql, params).fetchall()

    return [dict(row) for row in rows]


def _load_source_findings(
    connection: sqlite3.Connection,
    finding_ids: set[str],
) -> dict[str, dict]:
    """Resolve procedure source finding IDs to their original evidence."""

    if not finding_ids:
        return {}

    placeholders = ", ".join("?" for _ in finding_ids)

    rows = connection.execute(
        f"""
        SELECT
            f.id,
            f.finding_type,
            f.code,
            f.description,
            f.source,
            f.confidence,
            f.evidence_event_ids,
            d.id AS diagnosis_id,
            d.summary AS diagnosis_summary,
            d.experience_id,
            e.task AS source_task
        FROM findings f
        JOIN diagnoses d ON d.id = f.diagnosis_id
        LEFT JOIN experiences e ON e.id = d.experience_id
        WHERE f.id IN ({placeholders})
        """,
        tuple(finding_ids),
    ).fetchall()

    results = {}

    for row in rows:
        finding = dict(row)
        finding["evidence_event_ids"] = _json_value(
            finding["evidence_event_ids"], []
        )
        results[finding["id"]] = finding

    return results


def _load_application_evidence(
    connection: sqlite3.Connection,
    versions: list[dict],
    source_experience_ids: dict[str, set[str]],
) -> dict[str, dict]:
    """Load application evidence and calculate Core-compatible reliability."""

    version_ids = [version["id"] for version in versions]

    if not version_ids:
        return {}

    placeholders = ", ".join("?" for _ in version_ids)

    candidate_events = connection.execute(
        f"""
        SELECT *
        FROM execution_events
        WHERE name = 'procedure_applied'
        AND procedure_version_id IN ({placeholders})
        """,
        version_ids,
    ).fetchall()

    experience_ids = tuple(
        dict.fromkeys(row["experience_id"] for row in candidate_events)
    )

    if not experience_ids:
        return {
            version_id: {
                "applications": [],
                "reliability": {
                    "successes": 0,
                    "failures": 0,
                    "partial": 0,
                    "runs": 0,
                    "excluded": 0,
                    "success_rate": 0.0,
                },
            }
            for version_id in version_ids
        }

    experience_placeholders = ", ".join("?" for _ in experience_ids)

    # Load all procedure application events for these experiences.
    # Other versions must be included to detect ambiguous attribution.
    all_events = connection.execute(
        f"""
        SELECT *
        FROM execution_events
        WHERE name = 'procedure_applied'
        AND experience_id IN ({experience_placeholders})
        ORDER BY sequence_number, occurred_at
        """,
        experience_ids,
    ).fetchall()

    outcomes = connection.execute(
        f"""
        SELECT *
        FROM outcomes
        WHERE experience_id IN ({experience_placeholders})
        """,
        experience_ids,
    ).fetchall()

    outcomes_by_experience = {
        row["experience_id"]: dict(row)
        for row in outcomes
    }

    experiences = connection.execute(
        f"""
        SELECT id, task, agent_id
        FROM experiences
        WHERE id IN ({experience_placeholders})
        """,
        experience_ids,
    ).fetchall()

    experiences_by_id = {
        row["id"]: dict(row)
        for row in experiences
    }

    events_by_experience: dict[str, dict[str, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for row in all_events:
        event = dict(row)
        event["input"] = _json_value(event.get("input"), {})

        version_id = (
            event.get("procedure_version_id")
            or event["input"].get("procedure_version_id")
        )

        if version_id:
            events_by_experience[event["experience_id"]][
                version_id
            ].append(event)

    result = {}

    for version_id in version_ids:
        successes = 0
        failures = 0
        partial = 0
        excluded = 0
        applications = []

        source_ids = source_experience_ids.get(version_id, set())

        for experience_id in experience_ids:
            version_events = events_by_experience[experience_id]

            if version_id not in version_events:
                continue

            application_events = version_events[version_id]
            applied_version_ids = set(version_events)

            latest_application = max(
                application_events,
                key=lambda event: (
                    event["sequence_number"],
                    event["occurred_at"],
                ),
            )

            outcome = outcomes_by_experience.get(experience_id)
            experience = experiences_by_id.get(experience_id)

            followed = (
                latest_application["input"].get("followed") is True
            )

            # Apply the same attribution and exclusion rules as Core.
            exclusion_reason = None

            if len(applied_version_ids) != 1:
                exclusion_reason = "Multiple procedure versions applied"
            elif experience_id in source_ids:
                exclusion_reason = "Source experience"
            elif not followed:
                exclusion_reason = "Procedure not confirmed as followed"
            elif outcome is None:
                exclusion_reason = "No developer-provided outcome"
            elif outcome["status"] not in VALID_RELIABILITY_OUTCOMES:
                exclusion_reason = "Outcome is not usable for reliability"

            if exclusion_reason:
                excluded += 1
            else:
                outcome_status = outcome["status"]

                if outcome_status == "success":
                    successes += 1
                elif outcome_status == "failure":
                    failures += 1
                elif outcome_status == "partial_success":
                    partial += 1

            applications.append(
                {
                    "experience_id": experience_id,
                    "task": experience["task"] if experience else None,
                    "agent_id": experience["agent_id"] if experience else None,
                    "applied_at": latest_application["occurred_at"],
                    "procedure_followed": followed,
                    "outcome_status": (
                        outcome["status"] if outcome else None
                    ),
                    "outcome_summary": (
                        outcome["summary"] if outcome else None
                    ),
                    "reliability_eligible": exclusion_reason is None,
                    "exclusion_reason": exclusion_reason,
                }
            )

        runs = successes + failures + partial

        result[version_id] = {
            "applications": applications,
            "reliability": {
                "successes": successes,
                "failures": failures,
                "partial": partial,
                "runs": runs,
                "excluded": excluded,
                "success_rate": successes / runs if runs else 0.0,
            },
        }

    return result


def get_procedure(
    database_path: str | Path,
    procedure_id: str,
) -> dict | None:
    """Return a procedure, versions, steps, provenance and evidence."""

    with connect_database(database_path) as connection:
        procedure = connection.execute(
            """
            SELECT *
            FROM procedures
            WHERE id = ?
            """,
            (procedure_id,),
        ).fetchone()

        if procedure is None:
            return None

        versions = connection.execute(
            """
            SELECT *
            FROM procedure_versions
            WHERE procedure_id = ?
            ORDER BY version DESC
            """,
            (procedure_id,),
        ).fetchall()

        version_results = []
        all_finding_ids: set[str] = set()

        for version in versions:
            result = dict(version)

            json_fields = {
                "applicability": "applicability",
                "preconditions": "preconditions",
                "expected_outcomes": "expected_outcomes",
                "constraints": "constraints_json",
                "warnings": "warnings",
                "source_finding_ids": "source_finding_ids",
                "metadata": "metadata",
            }

            for output_field, database_field in json_fields.items():
                result[output_field] = _json_value(
                    result.pop(database_field), []
                    if output_field != "metadata"
                    else {}
                )

            all_finding_ids.update(result["source_finding_ids"])

            steps = connection.execute(
                """
                SELECT *
                FROM procedure_steps
                WHERE procedure_version_id = ?
                ORDER BY position
                """,
                (version["id"],),
            ).fetchall()

            result["steps"] = []

            for step in steps:
                step_result = dict(step)
                step_result["metadata"] = _json_value(
                    step_result.get("metadata"), {}
                )
                result["steps"].append(step_result)

            version_results.append(result)

        findings = _load_source_findings(
            connection,
            all_finding_ids,
        )

        source_experience_ids = {
            version["id"]: (
                {
                findings[finding_id]["experience_id"]
                for finding_id in version["source_finding_ids"]
                if finding_id in findings
            }
                | (
                    {version["source_experience_id"]}
                    if version.get("source_experience_id")
                    else set()
                )
            )
            for version in version_results
        }

        evidence = _load_application_evidence(
            connection,
            version_results,
            source_experience_ids,
        )

    for version in version_results:
        version["source_findings"] = [
            findings[finding_id]
            for finding_id in version["source_finding_ids"]
            if finding_id in findings
        ]

        version_evidence = evidence.get(version["id"], {})
        version["applications"] = version_evidence.get("applications", [])
        version["reliability"] = version_evidence.get(
            "reliability",
            {
                "successes": 0,
                "failures": 0,
                "partial": 0,
                "runs": 0,
                "excluded": 0,
                "success_rate": 0.0,
            },
        )

    return {
        **dict(procedure),
        "versions": version_results,
    }
