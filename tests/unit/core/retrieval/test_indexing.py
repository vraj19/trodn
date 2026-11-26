
import pytest

from trodn_core.procedures.models import (
    Procedure,
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)
from trodn_core.retrieval.indexing import ProcedureEmbeddingIndexer


pytestmark = pytest.mark.retrieval


class FakeProcedureRepository:
    def __init__(self, procedures=(), versions=()):
        self.procedures = {item.id: item for item in procedures}
        self.versions = {item.id: item for item in versions}

    def get(self, procedure_id):
        return self.procedures.get(procedure_id)

    def get_version(self, version_id):
        return self.versions.get(version_id)

    def get_versions_by_status(self, status):
        return tuple(
            version
            for version in self.versions.values()
            if version.status == status
        )


class FakeEmbeddingRepository:
    def __init__(self):
        self.embeddings = {}
        self.saved = []

    def get(self, version_id):
        return self.embeddings.get(version_id)

    def save(self, embedding):
        self.embeddings[embedding.procedure_version_id] = embedding
        self.saved.append(embedding)


class FakeEmbeddingProvider:
    provider = "test-provider"
    model = "test-model"
    model_version = "1"

    def __init__(self, fail=False, wrong_count=False):
        self.received_batches = []
        self.fail = fail
        self.wrong_count = wrong_count

    def embed_query(self, text):
        raise NotImplementedError

    def embed_documents(self, texts):
        self.received_batches.append(tuple(texts))

        if self.fail:
            raise RuntimeError("Embedding provider unavailable")

        vectors = tuple((0.1, 0.2, 0.3) for _ in texts)

        if self.wrong_count:
            return vectors[:-1]

        return vectors


def create_procedure(name="API recovery"):
    return Procedure(
        name=name,
        description="Recover from API rate limits.",
    )


def create_version(
    procedure,
    status=ProcedureVersionStatus.VALIDATED,
):
    return ProcedureVersion(
        procedure_id=procedure.id,
        version=1,
        steps=(ProcedureStep("Apply exponential backoff"),),
        status=status,
    )


def create_indexer(procedures, versions, batch_size=32, provider=None):
    procedure_repository = FakeProcedureRepository(
        procedures=procedures,
        versions=versions,
    )
    embedding_repository = FakeEmbeddingRepository()
    provider = provider or FakeEmbeddingProvider()

    indexer = ProcedureEmbeddingIndexer(
        procedure_repository=procedure_repository,
        embedding_repository=embedding_repository,
        embedding_provider=provider,
        batch_size=batch_size,
    )

    return indexer, embedding_repository, provider


def test_index_versions_batches_documents():
    procedure = create_procedure()
    versions = tuple(create_version(procedure) for _ in range(5))

    indexer, repository, provider = create_indexer(
        procedures=(procedure,),
        versions=versions,
        batch_size=2,
    )

    indexed = indexer.index_versions(
        tuple(version.id for version in versions)
    )

    assert indexed == tuple(version.id for version in versions)
    assert len(repository.saved) == 5

    assert [len(batch) for batch in provider.received_batches] == [
        2,
        2,
        1,
    ]


def test_index_versions_skips_existing_embeddings():
    procedure = create_procedure()
    versions = tuple(create_version(procedure) for _ in range(3))

    indexer, repository, provider = create_indexer(
        procedures=(procedure,),
        versions=versions,
        batch_size=2,
    )

    first_result = indexer.index_versions(
        tuple(version.id for version in versions)
    )

    assert len(first_result) == 3

    provider.received_batches.clear()

    second_result = indexer.index_versions(
        tuple(version.id for version in versions)
    )

    assert second_result == ()
    assert provider.received_batches == []
    assert len(repository.saved) == 3


def test_index_versions_deduplicates_version_ids():
    procedure = create_procedure()
    version = create_version(procedure)

    indexer, repository, provider = create_indexer(
        procedures=(procedure,),
        versions=(version,),
    )

    result = indexer.index_versions(
        (version.id, version.id)
    )

    assert result == (version.id,)
    assert len(repository.saved) == 1
    assert len(provider.received_batches) == 1


def test_index_versions_accepts_under_validation_version():
    procedure = create_procedure()
    version = create_version(
        procedure,
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )

    indexer, repository, provider = create_indexer(
        procedures=(procedure,),
        versions=(version,),
    )

    result = indexer.index_versions((version.id,))

    assert result == (version.id,)
    assert len(repository.saved) == 1
    assert len(provider.received_batches) == 1


@pytest.mark.parametrize(
    "status",
    [
        ProcedureVersionStatus.DRAFT,
        ProcedureVersionStatus.DEPRECATED,
    ],
)
def test_index_versions_rejects_non_indexable_versions(status):
    procedure = create_procedure()
    version = create_version(procedure, status=status)

    indexer, repository, provider = create_indexer(
        procedures=(procedure,),
        versions=(version,),
    )

    with pytest.raises(ValueError, match="not indexable"):
        indexer.index_versions((version.id,))

    assert repository.saved == []
    assert provider.received_batches == []


def test_index_versions_rejects_missing_version():
    procedure = create_procedure()

    indexer, _, _ = create_indexer(
        procedures=(procedure,),
        versions=(),
    )

    with pytest.raises(ValueError, match="Procedure version not found"):
        indexer.index_versions(("missing-version",))


def test_index_versions_propagates_provider_failure():
    procedure = create_procedure()
    versions = tuple(create_version(procedure) for _ in range(2))

    provider = FakeEmbeddingProvider(fail=True)

    indexer, repository, _ = create_indexer(
        procedures=(procedure,),
        versions=versions,
        provider=provider,
    )

    with pytest.raises(RuntimeError, match="Embedding provider unavailable"):
        indexer.index_versions(
            tuple(version.id for version in versions)
        )

    assert repository.saved == []


def test_index_versions_rejects_unexpected_vector_count():
    procedure = create_procedure()
    versions = tuple(create_version(procedure) for _ in range(2))

    provider = FakeEmbeddingProvider(wrong_count=True)

    indexer, repository, _ = create_indexer(
        procedures=(procedure,),
        versions=versions,
        provider=provider,
    )

    with pytest.raises(ValueError, match="unexpected result count"):
        indexer.index_versions(
            tuple(version.id for version in versions)
        )

    assert repository.saved == []


def test_index_versions_preserves_provider_metadata():
    procedure = create_procedure()
    version = create_version(procedure)

    indexer, repository, _ = create_indexer(
        procedures=(procedure,),
        versions=(version,),
    )

    indexer.index_versions((version.id,))

    embedding = repository.saved[0]

    assert embedding.provider == "test-provider"
    assert embedding.model == "test-model"
    assert embedding.model_version == "1"
    assert embedding.dimensions == 3


def test_index_all_eligible_versions():
    procedure = create_procedure()

    validated = create_version(
        procedure,
        status=ProcedureVersionStatus.VALIDATED,
    )
    under_validation = create_version(
        procedure,
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )
    draft = create_version(
        procedure,
        status=ProcedureVersionStatus.DRAFT,
    )
    deprecated = create_version(
        procedure,
        status=ProcedureVersionStatus.DEPRECATED,
    )

    indexer, repository, provider = create_indexer(
        procedures=(procedure,),
        versions=(
            validated,
            under_validation,
            draft,
            deprecated,
        ),
    )

    result = indexer.index_all_eligible_versions()

    assert set(result) == {
        validated.id,
        under_validation.id,
    }
    assert set(repository.embeddings) == {
        validated.id,
        under_validation.id,
    }
    assert len(repository.saved) == 2
    assert len(provider.received_batches) == 1


def test_index_all_eligible_versions_skips_existing_embeddings():
    procedure = create_procedure()

    validated = create_version(
        procedure,
        status=ProcedureVersionStatus.VALIDATED,
    )
    under_validation = create_version(
        procedure,
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )

    indexer, repository, provider = create_indexer(
        procedures=(procedure,),
        versions=(validated, under_validation),
    )

    first_result = indexer.index_all_eligible_versions()

    assert set(first_result) == {
        validated.id,
        under_validation.id,
    }

    provider.received_batches.clear()

    second_result = indexer.index_all_eligible_versions()

    assert second_result == ()
    assert provider.received_batches == []
    assert len(repository.saved) == 2


def test_index_version_remains_available():
    procedure = create_procedure()
    version = create_version(procedure)

    indexer, repository, _ = create_indexer(
        procedures=(procedure,),
        versions=(version,),
    )

    assert indexer.index_version(version.id) is True
    assert indexer.index_version(version.id) is False
    assert len(repository.saved) == 1


def test_batch_size_must_be_positive():
    procedure = create_procedure()

    with pytest.raises(ValueError, match="batch_size"):
        create_indexer(
            procedures=(procedure,),
            versions=(),
            batch_size=0,
        )

def test_index_versions_rejects_non_indexable_version_even_if_embedding_exists():
    procedure = create_procedure()
    version = create_version(
        procedure,
        status=ProcedureVersionStatus.VALIDATED,
    )

    indexer, repository, provider = create_indexer(
        procedures=(procedure,),
        versions=(version,),
    )

    # First index while the version is eligible.
    assert indexer.index_version(version.id) is True

    # Simulate a lifecycle transition using a replacement.
    indexer.procedure_repository.versions[version.id] = create_version(
        procedure,
        status=ProcedureVersionStatus.DEPRECATED,
    )

    with pytest.raises(ValueError, match="not indexable"):
        indexer.index_version(version.id)

    assert len(repository.saved) == 1
    assert len(provider.received_batches) == 1
