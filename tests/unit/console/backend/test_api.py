import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.console

from apps.trodn_console.backend.app import create_app
from trodn_core.storage.sqlite.database import SQLiteDatabase


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "trodn.db"
    db = SQLiteDatabase(path)

    try:
        with closing(db.connect()) as connection:
            connection.execute(
                """
                INSERT INTO experiences (
                    id,
                    agent_id,
                    task,
                    started_at,
                    metadata
                )
                VALUES (
                    'experience-1',
                    'test-agent',
                    'Recover from API rate limits',
                    '2026-11-29T10:00:00+00:00',
                    '{}'
                )
                """
            )

            connection.execute(
                """
                INSERT INTO diagnoses (
                    id,
                    experience_id,
                    summary,
                    created_at
                )
                VALUES (
                    'diagnosis-1',
                    'experience-1',
                    'API rate-limit diagnosis',
                    '2026-11-29T10:00:00+00:00'
                )
                """
            )

            connection.execute(
                """
                INSERT INTO findings (
                    id,
                    diagnosis_id,
                    position,
                    finding_type,
                    code,
                    description,
                    source,
                    confidence,
                    evidence_event_ids
                )
                VALUES (
                    'finding-1',
                    'diagnosis-1',
                    0,
                    'success',
                    'API_RATE_LIMIT',
                    'Retry after receiving a rate-limit response',
                    'observed',
                    0.95,
                    '[]'
                )
                """
            )

            connection.execute(
                """
                INSERT INTO procedures (
                    id, name, description, origin,
                    current_version, created_at
                )
                VALUES (
                    'proc-1',
                    'API recovery',
                    'Recover from API rate limits',
                    'learned',
                    1,
                    '2026-11-29T10:00:00+00:00'
                )
                """
            )

            connection.execute(
                """
                INSERT INTO procedure_versions (
                    id, procedure_id, version, status, created_at,
                    applicability, preconditions, expected_outcomes,
                    constraints_json, warnings, source_finding_ids,
                    metadata
                )
                VALUES (
                    'version-1',
                    'proc-1',
                    1,
                    'validated',
                    '2026-11-29T10:00:00+00:00',
                    '["customer_data_retrieval"]',
                    '["API request returned 429"]',
                    '["Customer profile retrieved"]',
                    '["Respect retry constraints"]',
                    '[]',
                    '["finding-1"]',
                    '{}'
                )
                """
            )

            connection.execute(
                """
                INSERT INTO procedure_steps (
                    id, procedure_version_id, position,
                    instruction, condition, expected_result, metadata
                )
                VALUES (
                    'step-1',
                    'version-1',
                    0,
                    'Inspect the API response',
                    NULL,
                    'Identify rate-limit response',
                    '{}'
                )
                """
            )

            connection.commit()

        yield path

    finally:
        db.close()


@pytest.fixture
def client(database):
    app = create_app(database)

    with TestClient(app) as test_client:
        yield test_client