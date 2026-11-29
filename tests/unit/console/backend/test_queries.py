
import json
import sqlite3

import pytest

from apps.trodn_console.backend.queries import (
    get_overview,
    get_procedure,
    list_procedures,
)

pytestmark = pytest.mark.console

@pytest.fixture
def database_path(tmp_path):
    path = tmp_path / "trodn.db"

    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE experiences (
                id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                task TEXT NOT NULL
            );

            CREATE TABLE diagnoses (
                id TEXT PRIMARY KEY,
                experience_id TEXT NOT NULL,
                summary TEXT NOT NULL
            );

            CREATE TABLE findings (
                id TEXT PRIMARY KEY,
                diagnosis_id TEXT NOT NULL,
                position INTEGER NOT NULL,
                finding_type TEXT NOT NULL,
                code TEXT,
                description TEXT NOT NULL,
                source TEXT,
                confidence REAL,
                evidence_event_ids TEXT
            );

            CREATE TABLE outcomes (
                experience_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                summary TEXT,
                evaluated_at TEXT,
                evaluator TEXT,
                evidence_event_ids TEXT,
                metrics TEXT,
                metadata TEXT
            );

            CREATE TABLE procedures (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT,
                origin TEXT NOT NULL,
                current_version INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE procedure_versions (
                id TEXT PRIMARY KEY,
                procedure_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                applicability TEXT,
                preconditions TEXT,
                expected_outcomes TEXT,
                constraints_json TEXT,
                warnings TEXT,
                source_finding_ids TEXT,
                metadata TEXT
            );

            CREATE TABLE procedure_steps (
                id TEXT PRIMARY KEY,
                procedure_version_id TEXT NOT NULL,
                position INTEGER NOT NULL,
                instruction TEXT NOT NULL,
                condition TEXT,
                expected_result TEXT,
                metadata TEXT
            );

            CREATE TABLE execution_events (
                id TEXT PRIMARY KEY,
                experience_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                sequence_number INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                name TEXT NOT NULL,
                procedure_version_id TEXT,
                occurred_at TEXT NOT NULL,
                input TEXT,
                output TEXT,
                metadata TEXT
            );
            """
        )

        connection.execute(
            """
            INSERT INTO procedures
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "procedure-1",
                "API Recovery",
                "Recover from transient API failures.",
                "learned",
                1,
                "2026-11-20T10:00:00Z",
            ),
        )

        connection.execute(
            """
            INSERT INTO procedure_versions
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "version-1",
                "procedure-1",
                1,
                "validated",
                "2026-11-20T10:00:00Z",
                json.dumps(["Transient API failures"]),
                json.dumps(["API is reachable"]),
                json.dumps(["Successful response"]),
                json.dumps(["Maximum three retries"]),
                json.dumps([]),
                json.dumps(["finding-1"]),
                json.dumps({}),
            ),
        )

        connection.execute(
            """
            INSERT INTO procedure_steps
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "step-1",
                "version-1",
                0,
                "Retry with exponential backoff.",
                "The API returns a transient error.",
                "The request succeeds.",
                json.dumps({}),
            ),
        )

        connection.execute(
            "INSERT INTO experiences VALUES (?, ?, ?)",
            ("source-exp", "agent-1", "Handle API rate limit"),
        )

        connection.execute(
            "INSERT INTO diagnoses VALUES (?, ?, ?)",
            (
                "diagnosis-1",
                "source-exp",
                "Repeated requests caused rate limiting.",
            ),
        )

        connection.execute(
            """
            INSERT INTO findings
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "finding-1",
                "diagnosis-1",
                0,
                "failure",
                "API_RATE_LIMIT",
                "Repeated requests caused rate limiting.",
                "observed",
                0.95,
                json.dumps(["event-1"]),
            ),
        )

        connection.execute(
            "INSERT INTO experiences VALUES (?, ?, ?)",
            ("success-exp", "agent-1", "Recover from API rate limit"),
        )

        connection.execute(
            "INSERT INTO outcomes (experience_id, status, summary)"
            " VALUES (?, ?, ?)",
            (
                "success-exp",
                "success",
                "Request recovered successfully.",
            ),
        )

        connection.execute(
            "INSERT INTO execution_events VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "application-1",
                "success-exp",
                "agent-1",
                1,
                "action",
                "procedure_applied",
                "version-1",
                "2026-11-21T10:00:00Z",
                json.dumps({"followed": True}),
                json.dumps({}),
                json.dumps({}),
            ),
        )

    return path


def test_list_procedures_supports_search_status_and_origin(database_path):
    results = list_procedures(
        database_path,
        query="API",
        status="validated",
        origin="learned",
    )

    assert len(results) == 1
    assert results[0]["name"] == "API Recovery"
    assert results[0]["latest_status"] == "validated"


def test_overview_returns_library_statistics(database_path):
    result = get_overview(database_path)

    assert result["total_procedures"] == 1
    assert result["learned_procedures"] == 1
    assert result["authored_procedures"] == 0
    assert result["validated_procedures"] == 1
    assert result["total_experiences"] == 2


def test_procedure_detail_includes_steps_and_source_findings(database_path):
    result = get_procedure(database_path, "procedure-1")

    assert result is not None
    assert result["name"] == "API Recovery"

    version = result["versions"][0]

    assert version["status"] == "validated"
    assert version["steps"][0]["instruction"] == (
        "Retry with exponential backoff."
    )
    assert version["source_findings"][0]["id"] == "finding-1"
    assert version["source_findings"][0]["source_task"] == (
        "Handle API rate limit"
    )

    assert len(version["source_findings"]) == 1

    finding = version["source_findings"][0]

    assert finding["id"] == "finding-1"
    assert finding["finding_type"] == "failure"
    assert finding["code"] == "API_RATE_LIMIT"
    assert finding["diagnosis_summary"] == "Repeated requests caused rate limiting."
    assert finding["source_task"] == "Handle API rate limit"


def test_reliability_uses_developer_outcomes(database_path):
    result = get_procedure(database_path, "procedure-1")

    assert result is not None

    reliability = result["versions"][0]["reliability"]

    assert reliability == {
        "successes": 1,
        "failures": 0,
        "partial": 0,
        "runs": 1,
        "excluded": 0,
        "success_rate": 1.0,
    }


def test_source_experience_is_excluded_from_reliability(database_path):
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO execution_events VALUES
            (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "source-application",
                "source-exp",
                "agent-1",
                1,
                "action",
                "procedure_applied",
                "version-1",
                "2026-11-21T11:00:00Z",
                json.dumps({"followed": True}),
                json.dumps({}),
                json.dumps({}),
            ),
        )

        connection.execute(
            """
            INSERT INTO outcomes (experience_id, status, summary)
            VALUES (?, ?, ?)
            """,
            (
                "source-exp",
                "success",
                "Original source execution.",
            ),
        )

    result = get_procedure(database_path, "procedure-1")

    assert result is not None

    reliability = result["versions"][0]["reliability"]

    # Source experience is not counted as an independent application.
    assert reliability["successes"] == 1
    assert reliability["runs"] == 1
    assert reliability["excluded"] == 1


def test_missing_procedure_returns_none(database_path):
    assert get_procedure(database_path, "missing") is None
