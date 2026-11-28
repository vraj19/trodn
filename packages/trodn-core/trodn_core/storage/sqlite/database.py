
import re
import sqlite3
from pathlib import Path
from uuid import uuid4
from contextlib import closing

class SQLiteDatabase:
    """Manages SQLite connections and schema migrations."""

    MIGRATION_PATTERN = re.compile(r"^(\d+)_.+\.sql$")

    def __init__(
        self,
        database_path: str | Path,
        migrations_dir: str | Path | None = None,
    ) -> None:
        self.database_path = str(database_path)
        self._anchor_connection: sqlite3.Connection | None = None

        if self.database_path == ":memory:":
            self.database_path = (
                f"file:trodn_{uuid4().hex}?mode=memory&cache=shared"
            )
            self._anchor_connection = self._create_connection()
        else:
            Path(self.database_path).parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        self.migrations_dir = (
            Path(migrations_dir)
            if migrations_dir is not None
            else Path(__file__).parent / "migrations"
        )

        self.initialize()

    def _create_connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            uri=self.database_path.startswith("file:"),
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def connect(self) -> sqlite3.Connection:
        """Create a connection with foreign-key enforcement enabled."""
        return self._create_connection()

    def close(self) -> None:
        """Close the persistent in-memory database connection."""
        if self._anchor_connection is not None:
            self._anchor_connection.close()
            self._anchor_connection = None

    def initialize(self) -> None:
        """Initialize the database and apply pending migrations."""

        self.migrations_dir.mkdir(parents=True, exist_ok=True)

        with closing(self.connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

        self._apply_migrations()

    def _discover_migrations(
        self,
    ) -> list[tuple[int, str, Path]]:
        migrations = []

        for path in self.migrations_dir.glob("*.sql"):
            match = self.MIGRATION_PATTERN.match(path.name)

            if match is None:
                raise ValueError(
                    f"Invalid migration filename: {path.name}"
                )

            version = int(match.group(1))
            migrations.append((version, path.name, path))

        migrations.sort(key=lambda item: item[0])

        versions = [item[0] for item in migrations]

        if len(versions) != len(set(versions)):
            raise ValueError(
                "Migration versions must be unique"
            )

        return migrations

    def _apply_migrations(self) -> None:
        migrations = self._discover_migrations()

        with closing(self.connect()) as connection:
            applied_versions = {
                row["version"]
                for row in connection.execute(
                    "SELECT version FROM schema_migrations"
                ).fetchall()
            }

            latest_available = max(
                (version for version, _, _ in migrations),
                default=0,
            )

            latest_applied = max(applied_versions, default=0)

            if latest_applied > latest_available:
                raise RuntimeError(
                    "Database schema is newer than this Trodn version. "
                    f"Database version: {latest_applied}, "
                    f"supported version: {latest_available}."
                )

        for version, name, path in migrations:
            if version in applied_versions:
                continue

            self._execute_migration(
                version,
                name,
                path.read_text(encoding="utf-8"),
            )

    def _execute_migration(
        self,
        version: int,
        name: str,
        sql: str,
    ) -> None:
        connection = self.connect()

        try:
            connection.executescript(
                f"""
                BEGIN IMMEDIATE;

                {sql}

                INSERT INTO schema_migrations (version, name)
                VALUES ({version}, '{name.replace("'", "''")}');

                COMMIT;
                """
            )
        except Exception:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()
