
import sqlite3

import pytest

from trodn_core.storage.sqlite.database import SQLiteDatabase


pytestmark = pytest.mark.sqlite

def test_database_creates_file_and_migration_table(tmp_path):
    database_path = tmp_path / "nested" / "trodn.db"

    database = SQLiteDatabase(
        database_path,
        migrations_dir=tmp_path / "migrations",
    )

    assert database_path.exists()

    with database.connect() as connection:
        result = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name = 'schema_migrations'
            """
        ).fetchone()

    assert result is not None


def test_applies_pending_migration(tmp_path):
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()

    (migrations_dir / "001_initial.sql").write_text(
        """
        CREATE TABLE test_items (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL
        );
        """,
        encoding="utf-8",
    )

    database = SQLiteDatabase(
        tmp_path / "trodn.db",
        migrations_dir=migrations_dir,
    )

    with database.connect() as connection:
        table = connection.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name = 'test_items'
            """
        ).fetchone()

        migration = connection.execute(
            "SELECT * FROM schema_migrations"
        ).fetchone()

    assert table is not None
    assert migration["version"] == 1
    assert migration["name"] == "001_initial.sql"


def test_does_not_apply_migration_twice(tmp_path):
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()

    migration_file = migrations_dir / "001_initial.sql"
    migration_file.write_text(
        """
        CREATE TABLE test_items (
            id INTEGER PRIMARY KEY
        );
        """,
        encoding="utf-8",
    )

    database_path = tmp_path / "trodn.db"

    SQLiteDatabase(database_path, migrations_dir)

    # Reinitializing must not attempt to recreate the table.
    SQLiteDatabase(database_path, migrations_dir)

    with sqlite3.connect(database_path) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM schema_migrations"
        ).fetchone()[0]

    assert count == 1


def test_failed_migration_is_not_recorded(tmp_path):
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()

    (migrations_dir / "001_invalid.sql").write_text(
        "CREATE TABLE broken (",
        encoding="utf-8",
    )

    with pytest.raises(sqlite3.Error):
        SQLiteDatabase(
            tmp_path / "trodn.db",
            migrations_dir,
        )

    with sqlite3.connect(tmp_path / "trodn.db") as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM schema_migrations"
        ).fetchone()[0]

    assert count == 0


def test_rejects_duplicate_migration_versions(tmp_path):
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()

    (migrations_dir / "001_first.sql").write_text(
        "CREATE TABLE first_table (id INTEGER);",
        encoding="utf-8",
    )

    (migrations_dir / "001_second.sql").write_text(
        "CREATE TABLE second_table (id INTEGER);",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unique"):
        SQLiteDatabase(
            tmp_path / "trodn.db",
            migrations_dir,
        )

def test_foreign_keys_are_enabled(tmp_path):
    database = SQLiteDatabase(
        tmp_path / "trodn.db",
        migrations_dir=tmp_path / "migrations",
    )

    with database.connect() as connection:
        enabled = connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0]

    assert enabled == 1


def test_rejects_newer_database_schema(tmp_path):
    database_path = tmp_path / "trodn.db"
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            INSERT INTO schema_migrations (version, name)
            VALUES (99, '099_future.sql')
            """
        )

    with pytest.raises(RuntimeError, match="newer than this Trodn"):
        SQLiteDatabase(database_path, migrations_dir)
