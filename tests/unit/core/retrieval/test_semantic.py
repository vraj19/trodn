
from types import SimpleNamespace

import numpy as np
import pytest
from datetime import datetime, timezone

from trodn_core.procedures.models import ProcedureVersionStatus
from trodn_core.retrieval.semantic import SemanticMatcher
from trodn_core.retrieval.embeddings import StoredEmbedding

pytestmark = pytest.mark.retrieval

class FakeEmbeddingProvider:
    provider = "test-provider"
    model = "test-model"
    model_version = "1"

    def __init__(self):
        self.query_calls = 0
        self.document_calls = 0
        self.query_error = None

    def embed_query(self, text):
        self.query_calls += 1

        if self.query_error is not None:
            raise self.query_error

        if "database" in text:
            return (1.0, 0.0, 0.0)

        if "network" in text:
            return (0.0, 1.0, 0.0)

        return (0.0, 0.0, 1.0)

    def embed_documents(self, texts):
        self.document_calls += 1
        return [(1.0, 0.0, 0.0) for _ in texts]


class FakeEmbeddingRepository:
    def __init__(self, embeddings=()):
        self.embeddings = {
            embedding.procedure_version_id: embedding
            for embedding in embeddings
        }
        self.get_all_calls = 0

    def get(self, version_id):
        return self.embeddings.get(version_id)

    def get_all(self):
        self.get_all_calls += 1
        return tuple(self.embeddings.values())

    def save(self, embedding):
        self.embeddings[embedding.procedure_version_id] = embedding


class FakeProcedureRepository:
    def __init__(self, versions=()):
        self.versions = {
            version.id: version
            for version in versions
        }

    def get_versions_by_status(self, status):
        return tuple(
            version
            for version in self.versions.values()
            if version.status == status
        )

    def set_status(self, version_id, status):
        self.versions[version_id] = SimpleNamespace(
            id=version_id,
            status=status,
        )


def make_version(version_id, status):
    return SimpleNamespace(id=version_id, status=status)


def make_embedding(
    version_id,
    vector=(1.0, 0.0, 0.0),
    provider="test-provider",
    model="test-model",
    model_version="1",
):
    return StoredEmbedding(
        procedure_version_id=version_id,
        vector=vector,
        provider=provider,
        model=model,
        model_version=model_version,
        dimensions=len(vector),
        created_at=datetime.now(timezone.utc),
    )


def make_matcher(
    versions,
    embeddings,
    *,
    cache_size=256,
    expected_provider_errors=(),
):
    provider = FakeEmbeddingProvider()
    embedding_repository = FakeEmbeddingRepository(embeddings)
    procedure_repository = FakeProcedureRepository(versions)

    matcher = SemanticMatcher(
        embedding_provider=provider,
        embedding_repository=embedding_repository,
        procedure_repository=procedure_repository,
        cache_size=cache_size,
        expected_provider_errors=expected_provider_errors,
    )

    return (
        matcher,
        provider,
        embedding_repository,
        procedure_repository,
    )


def test_match_returns_only_validated_versions():
    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
        make_version("under-validation-1", ProcedureVersionStatus.UNDER_VALIDATION),
        make_version("draft-1", ProcedureVersionStatus.DRAFT),
        make_version("deprecated-1", ProcedureVersionStatus.DEPRECATED),
    ]

    embeddings = [
        make_embedding("validated-1"),
        make_embedding("under-validation-1"),
        make_embedding("draft-1"),
        make_embedding("deprecated-1"),
    ]

    matcher, _, _, _ = make_matcher(versions, embeddings)

    results = matcher.match("database operation")

    assert [result.procedure_version_id for result in results] == [
        "validated-1"
    ]


def test_match_candidates_returns_validated_and_under_validation_versions():
    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
        make_version("under-validation-1", ProcedureVersionStatus.UNDER_VALIDATION),
        make_version("draft-1", ProcedureVersionStatus.DRAFT),
        make_version("deprecated-1", ProcedureVersionStatus.DEPRECATED),
    ]

    embeddings = [
        make_embedding("validated-1"),
        make_embedding("under-validation-1"),
        make_embedding("draft-1"),
        make_embedding("deprecated-1"),
    ]

    matcher, _, _, _ = make_matcher(versions, embeddings)

    results = matcher.match_candidates("database operation")

    result_ids = {
        result.procedure_version_id
        for result in results
    }

    assert result_ids == {
        "validated-1",
        "under-validation-1",
    }


def test_validated_index_and_candidate_index_are_independent():
    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
        make_version("under-validation-1", ProcedureVersionStatus.UNDER_VALIDATION),
    ]

    embeddings = [
        make_embedding("validated-1"),
        make_embedding("under-validation-1"),
    ]

    matcher, _, _, _ = make_matcher(versions, embeddings)

    validated = matcher.match("database")
    candidates = matcher.match_candidates("database")

    assert len(validated) == 1
    assert len(candidates) == 2


def test_query_embedding_is_shared_between_both_indexes():
    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
        make_version("under-validation-1", ProcedureVersionStatus.UNDER_VALIDATION),
    ]

    embeddings = [
        make_embedding("validated-1"),
        make_embedding("under-validation-1"),
    ]

    matcher, provider, _, _ = make_matcher(versions, embeddings)

    matcher.match("database")
    matcher.match_candidates("database")

    assert provider.query_calls == 1


def test_different_queries_generate_separate_query_embeddings():
    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
    ]

    embeddings = [make_embedding("validated-1")]

    matcher, provider, _, _ = make_matcher(versions, embeddings)

    matcher.match("database")
    matcher.match("network")

    assert provider.query_calls == 2


def test_query_cache_respects_configured_size():
    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
    ]

    embeddings = [make_embedding("validated-1")]

    matcher, provider, _, _ = make_matcher(
        versions,
        embeddings,
        cache_size=1,
    )

    matcher.match("database")
    matcher.match("network")
    matcher.match("database")

    assert provider.query_calls == 3


def test_cache_size_zero_disables_query_cache():
    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
    ]

    embeddings = [make_embedding("validated-1")]

    matcher, provider, _, _ = make_matcher(
        versions,
        embeddings,
        cache_size=0,
    )

    matcher.match("database")
    matcher.match("database")

    assert provider.query_calls == 2


def test_embedding_repository_is_loaded_once_until_refresh():
    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
    ]

    embeddings = [make_embedding("validated-1")]

    matcher, _, embedding_repository, _ = make_matcher(
        versions,
        embeddings,
    )

    matcher.match("database")
    matcher.match_candidates("database")

    assert embedding_repository.get_all_calls == 1

    matcher.refresh()

    assert embedding_repository.get_all_calls == 2


def test_refresh_updates_indexes_after_status_transition():
    versions = [
        make_version(
            "under-validation-1",
            ProcedureVersionStatus.UNDER_VALIDATION,
        ),
    ]

    embeddings = [make_embedding("under-validation-1")]

    matcher, _, _, procedure_repository = make_matcher(
        versions,
        embeddings,
    )

    assert matcher.match("database") == ()
    assert len(matcher.match_candidates("database")) == 1

    procedure_repository.set_status(
        "under-validation-1",
        ProcedureVersionStatus.VALIDATED,
    )

    matcher.refresh()

    assert len(matcher.match("database")) == 1
    assert len(matcher.match_candidates("database")) == 1


def test_refresh_removes_deprecated_versions_from_both_indexes():
    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
    ]

    embeddings = [make_embedding("validated-1")]

    matcher, _, _, procedure_repository = make_matcher(
        versions,
        embeddings,
    )

    assert len(matcher.match("database")) == 1

    procedure_repository.set_status(
        "validated-1",
        ProcedureVersionStatus.DEPRECATED,
    )

    matcher.refresh()

    assert matcher.match("database") == ()
    assert matcher.match_candidates("database") == ()


def test_empty_embedding_repository_returns_empty_results():
    matcher, _, _, _ = make_matcher([], [])

    assert matcher.match("database") == ()
    assert matcher.match_candidates("database") == ()


def test_embeddings_without_matching_versions_are_ignored():
    embeddings = [
        make_embedding("missing-version"),
    ]

    matcher, _, _, _ = make_matcher([], embeddings)

    assert matcher.match("database") == ()
    assert matcher.match_candidates("database") == ()


def test_embeddings_from_incompatible_provider_are_ignored():
    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
    ]

    embeddings = [
        make_embedding(
            "validated-1",
            provider="another-provider",
        ),
    ]

    matcher, _, _, _ = make_matcher(versions, embeddings)

    assert matcher.match("database") == ()


def test_inconsistent_stored_dimensions_raise_error():
    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
        make_version("validated-2", ProcedureVersionStatus.VALIDATED),
    ]

    embeddings = [
        make_embedding("validated-1", vector=(1.0, 0.0, 0.0)),
        make_embedding("validated-2", vector=(1.0, 0.0)),
    ]

    matcher, _, _, _ = make_matcher(versions, embeddings)

    with pytest.raises(
        ValueError,
        match="Stored embedding dimensions are inconsistent",
    ):
        matcher.match("database")


@pytest.mark.parametrize(
    "query",
    ["", " ", "\n"],
)
def test_empty_query_raises_error(query):
    matcher, _, _, _ = make_matcher([], [])

    with pytest.raises(ValueError, match="query must not be empty"):
        matcher.match(query)


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_limit_raises_error(limit):
    matcher, _, _, _ = make_matcher([], [])

    with pytest.raises(ValueError, match="limit must be >= 1"):
        matcher.match("database", limit=limit)


def test_results_are_limited():
    versions = [
        make_version(f"validated-{i}", ProcedureVersionStatus.VALIDATED)
        for i in range(5)
    ]

    embeddings = [
        make_embedding(f"validated-{i}")
        for i in range(5)
    ]

    matcher, _, _, _ = make_matcher(versions, embeddings)

    results = matcher.match("database", limit=2)

    assert len(results) == 2


def test_similarity_is_cosine_similarity_for_normalized_vectors():
    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
    ]

    embeddings = [
        make_embedding(
            "validated-1",
            vector=(3.0, 0.0, 0.0),
        ),
    ]

    matcher, _, _, _ = make_matcher(versions, embeddings)

    results = matcher.match("database")

    assert len(results) == 1
    assert results[0].similarity == pytest.approx(1.0)


def test_expected_provider_error_returns_none():
    class ProviderError(Exception):
        pass

    matcher, provider, _, _ = make_matcher(
        [],
        [],
        expected_provider_errors=(ProviderError,),
    )

    provider.query_error = ProviderError("temporary failure")

    assert matcher.match("database") is None


def test_unexpected_provider_error_is_propagated():
    class ProviderError(Exception):
        pass

    matcher, provider, _, _ = make_matcher([], [])

    provider.query_error = ProviderError("unexpected failure")

    with pytest.raises(ProviderError):
        matcher.match("database")


def test_zero_query_embedding_raises_error():
    class ZeroEmbeddingProvider(FakeEmbeddingProvider):
        def embed_query(self, text):
            self.query_calls += 1
            return (0.0, 0.0, 0.0)

    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
    ]

    embeddings = [make_embedding("validated-1")]

    provider = ZeroEmbeddingProvider()

    matcher = SemanticMatcher(
        embedding_provider=provider,
        embedding_repository=FakeEmbeddingRepository(embeddings),
        procedure_repository=FakeProcedureRepository(versions),
    )

    with pytest.raises(ValueError, match="zero vector"):
        matcher.match("database")


def test_non_finite_query_embedding_raises_error():
    class InvalidEmbeddingProvider(FakeEmbeddingProvider):
        def embed_query(self, text):
            self.query_calls += 1
            return (float("nan"), 0.0, 0.0)

    versions = [
        make_version("validated-1", ProcedureVersionStatus.VALIDATED),
    ]

    embeddings = [make_embedding("validated-1")]

    provider = InvalidEmbeddingProvider()

    matcher = SemanticMatcher(
        embedding_provider=provider,
        embedding_repository=FakeEmbeddingRepository(embeddings),
        procedure_repository=FakeProcedureRepository(versions),
    )

    with pytest.raises(ValueError, match="finite"):
        matcher.match("database")
