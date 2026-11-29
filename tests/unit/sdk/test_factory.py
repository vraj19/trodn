
from unittest.mock import Mock

import pytest

from trodn.client import Trodn
from trodn.config import TrodnConfig
from trodn.factory import create_local_trodn

pytestmark = pytest.mark.sdk


def test_config_has_expected_defaults():
    config = TrodnConfig()

    assert config.database_path == "trodn.db"
    assert config.embedding_provider is None


def test_config_rejects_empty_database_path():
    with pytest.raises(ValueError, match="database_path"):
        TrodnConfig(database_path="   ")


def test_factory_creates_local_recording_instance(tmp_path, monkeypatch):
    # Ensure no auto-detection from env
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    
    path = tmp_path / "trodn.db"

    trodn = create_local_trodn(
        TrodnConfig(database_path=path)
    )

    try:
        assert isinstance(trodn, Trodn)
        assert trodn.experience_repository is not None
        assert trodn.event_repository is not None
        assert trodn.outcome_repository is not None
        assert trodn.procedure_retriever is None
        assert trodn.learning_coordinator is None
    finally:
        trodn.close()


def test_local_creates_recording_instance(tmp_path, monkeypatch):
    # Ensure no auto-detection from env
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    
    trodn = Trodn.local(path=str(tmp_path / "trodn.db"))

    try:
        assert trodn.experience_repository is not None
        assert trodn.event_repository is not None
        assert trodn.outcome_repository is not None
        assert trodn.procedure_retriever is None
    finally:
        trodn.close()


def test_local_configures_semantic_retrieval(
    tmp_path,
    monkeypatch,
):
    import trodn.factory as factory

    provider = Mock()

    semantic_matcher = Mock()
    hybrid_retriever = Mock()

    monkeypatch.setattr(
        factory,
        "SemanticMatcher",
        lambda **kwargs: semantic_matcher,
    )

    monkeypatch.setattr(
        factory,
        "HybridProcedureRetriever",
        lambda **kwargs: hybrid_retriever,
    )

    trodn = create_local_trodn(
        TrodnConfig(
            database_path=tmp_path / "trodn.db",
            embedding_provider=provider,
        )
    )

    try:
        assert trodn.procedure_retriever is hybrid_retriever
    finally:
        trodn.close()


def test_close_releases_in_memory_database():
    trodn = Trodn.local(path=":memory:")

    database = trodn._database

    assert database is not None
    assert database._anchor_connection is not None

    trodn.close()

    assert database._anchor_connection is None
    assert trodn._database is None


def test_context_manager_closes_database():
    with Trodn.local(path=":memory:") as trodn:
        database = trodn._database

        assert database is not None
        assert database._anchor_connection is not None

    assert database._anchor_connection is None

def test_close_is_idempotent():
    trodn = Trodn.local(path=":memory:")

    database = trodn._database

    trodn.close()
    trodn.close()

    assert database._anchor_connection is None
    assert trodn._database is None