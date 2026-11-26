
from datetime import datetime, timezone

import pytest
import sqlite3

from trodn_core.retrieval.embeddings import StoredEmbedding
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.embeddings import SQLiteEmbeddingRepository


pytestmark = pytest.mark.sqlite


class TestSQLiteEmbeddingRepository:

    @pytest.fixture
    def setup_repository(self, tmp_path):
        migrations_dir = tmp_path / "migrations"
        migrations_dir.mkdir()

        # Minimal schema required by the embedding foreign key.
        (migrations_dir / "001_base.sql").write_text(
            """
            CREATE TABLE procedure_versions (
                id TEXT PRIMARY KEY
            );
            """,
            encoding="utf-8",
        )

        (migrations_dir / "002_embeddings.sql").write_text(
            ( 
                "CREATE TABLE procedure_embeddings ("
                "procedure_version_id TEXT PRIMARY KEY,"
                "vector BLOB NOT NULL,"
                "dimensions INTEGER NOT NULL,"
                "provider TEXT NOT NULL,"
                "model TEXT NOT NULL,"
                "model_version TEXT,"
                "created_at TEXT NOT NULL,"
                "FOREIGN KEY (procedure_version_id) "
                "REFERENCES procedure_versions(id) ON DELETE CASCADE"
                ");"
            ),
            encoding="utf-8",
        )

        database = SQLiteDatabase(
            tmp_path / "test.db",
            migrations_dir=migrations_dir,
        )

        with database.connect() as connection:
            connection.execute(
                "INSERT INTO procedure_versions (id) VALUES (?)",
                ("version-1",),
            )

        return SQLiteEmbeddingRepository(database)

    def test_save_and_get_embedding(self, setup_repository):
        repository = setup_repository

        embedding = StoredEmbedding(
            procedure_version_id="version-1",
            vector=(0.1, 0.2, 0.3),
            provider="local",
            model="test-model",
            model_version="1",
            dimensions=3,
            created_at=datetime.now(timezone.utc),
        )

        repository.save(embedding)

        retrieved = repository.get("version-1")

        assert retrieved is not None
        assert retrieved.procedure_version_id == "version-1"
        assert retrieved.vector == pytest.approx((0.1, 0.2, 0.3))
        assert retrieved.provider == "local"
        assert retrieved.model == "test-model"
        assert retrieved.model_version == "1"
        assert retrieved.dimensions == 3

    def test_get_missing_embedding_returns_none(self, setup_repository):
        assert setup_repository.get("missing") is None

    def test_delete_embedding(self, setup_repository):
        repository = setup_repository

        embedding = StoredEmbedding(
            procedure_version_id="version-1",
            vector=(0.1, 0.2),
            provider="local",
            model="test-model",
            model_version=None,
            dimensions=2,
            created_at=datetime.now(timezone.utc),
        )

        repository.save(embedding)
        repository.delete("version-1")

        assert repository.get("version-1") is None

    def test_save_rejects_duplicate_embedding(self, setup_repository):
        repository = setup_repository

        embedding = StoredEmbedding(
            procedure_version_id="version-1",
            vector=(0.1, 0.2),
            provider="local",
            model="test-model",
            model_version="1",
            dimensions=2,
            created_at=datetime.now(timezone.utc),
        )

        repository.save(embedding)

        with pytest.raises(sqlite3.IntegrityError):
            repository.save(embedding)

    def test_get_all_returns_all_embeddings(self, setup_repository):
        repository = setup_repository

        with repository.database.connect() as connection:
            connection.execute(
                "INSERT INTO procedure_versions (id) VALUES (?)",
                ("version-2",),
            )

        embeddings = (
            StoredEmbedding(
                procedure_version_id="version-1",
                vector=(0.1, 0.2),
                provider="local",
                model="test-model",
                model_version="1",
                dimensions=2,
                created_at=datetime.now(timezone.utc),
            ),
            StoredEmbedding(
                procedure_version_id="version-2",
                vector=(0.3, 0.4),
                provider="local",
                model="test-model",
                model_version="1",
                dimensions=2,
                created_at=datetime.now(timezone.utc),
            ),
        )

        for embedding in embeddings:
            repository.save(embedding)

        results = repository.get_all()

        assert len(results) == 2
        assert {item.procedure_version_id for item in results} == {
            "version-1",
            "version-2",
        }


    def test_get_all_returns_empty_tuple(self, setup_repository):
        assert setup_repository.get_all() == ()
