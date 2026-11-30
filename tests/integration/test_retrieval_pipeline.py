
import pytest
from dataclasses import replace
from trodn_core.procedures.models import (
    Procedure,
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)
from trodn_core.retrieval.applicability import ApplicabilityPolicy
from trodn_core.retrieval.hybrid_retriever import HybridProcedureRetriever
from trodn_core.retrieval.indexing import ProcedureEmbeddingIndexer
from trodn_core.retrieval.models import (
    RetrievalQuery,
    ReuseDecision,
)
from trodn_core.retrieval.semantic import SemanticMatcher
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.embeddings import SQLiteEmbeddingRepository
from trodn_core.storage.sqlite.procedures import SQLiteProcedureRepository

pytestmark = pytest.mark.integration


class FakeEmbeddingProvider:
    """Deterministic embedding provider for integration testing."""

    provider = "test"
    model = "test-model"
    model_version = "1"

    def embed_query(self, text: str) -> tuple[float, ...]:
        return (1.0, 0.0, 0.0)

    def embed_documents(
        self,
        texts,
    ) -> tuple[tuple[float, ...], ...]:
        return tuple(
            (1.0, 0.0, 0.0)
            for _ in texts
        )


def test_validated_procedure_can_be_indexed_and_retrieved(tmp_path):
    database = SQLiteDatabase(tmp_path / "trodn.db")

    procedure_repository = SQLiteProcedureRepository(database)
    embedding_repository = SQLiteEmbeddingRepository(database)
    embedding_provider = FakeEmbeddingProvider()

    # Validated procedure: eligible for retrieval.
    procedure = Procedure(
        name="Database recovery",
        description="Recover a failed database service safely.",
    )

    validated_version = ProcedureVersion(
        procedure_id=procedure.id,
        version=1,
        status=ProcedureVersionStatus.VALIDATED,
        steps=(
            ProcedureStep(
                instruction="Check database health.",
                expected_result="Database health status is known.",
            ),
            ProcedureStep(
                instruction="Restart the database service if required.",
                expected_result="Database service is operational.",
            ),
        ),
        applicability=("database recovery",),
    )

    # Under-validation procedure: now eligible for normal retrieval.
    candidate_procedure = Procedure(
        name="Database connection recovery",
        description="Investigate and recover database connections.",
    )

    candidate_version = ProcedureVersion(
        procedure_id=candidate_procedure.id,
        version=1,
        status=ProcedureVersionStatus.UNDER_VALIDATION,
        steps=(
            ProcedureStep(
                instruction="Inspect database connection failures.",
                expected_result="Connection failure cause is identified.",
            ),
        ),
        applicability=("database recovery",),
    )

    procedure_repository.save(procedure)
    procedure_repository.save_version(validated_version)

    procedure_repository.save(candidate_procedure)
    procedure_repository.save_version(candidate_version)

    indexer = ProcedureEmbeddingIndexer(
        procedure_repository=procedure_repository,
        embedding_repository=embedding_repository,
        embedding_provider=embedding_provider,
    )

    indexed_ids = indexer.index_all_eligible_versions()

    assert set(indexed_ids) == {
        validated_version.id,
        candidate_version.id,
    }

    # Both eligible versions should have persisted embeddings.
    for version_id in indexed_ids:
        stored_embedding = embedding_repository.get(version_id)

        assert stored_embedding is not None
        assert stored_embedding.provider == "test"
        assert stored_embedding.model == "test-model"
        assert stored_embedding.dimensions == 3

    # Re-indexing should skip existing embeddings.
    assert indexer.index_version(validated_version.id) is False
    assert indexer.index_version(candidate_version.id) is False

    semantic_matcher = SemanticMatcher(
        embedding_provider=embedding_provider,
        embedding_repository=embedding_repository,
        procedure_repository=procedure_repository,
    )

    # Rebuild both in-memory indexes from persisted embeddings.
    semantic_matcher.refresh()

    # Normal semantic retrieval must return validated versions only.
    semantic_matches = semantic_matcher.match(
        "database recovery",
        limit=5,
    )

    assert semantic_matches is not None
    assert len(semantic_matches) == 1
    assert semantic_matches[0].procedure_version_id == (
        validated_version.id
    )

    # Candidate matching can include under-validation versions.
    candidate_matches = semantic_matcher.match_candidates(
        "database recovery",
        limit=5,
    )

    assert candidate_matches is not None

    candidate_ids = {
        match.procedure_version_id
        for match in candidate_matches
    }

    assert candidate_ids == {
        validated_version.id,
        candidate_version.id,
    }

    # Hybrid retrieval should expose both validated and under-validation
    # procedures.
    retriever = HybridProcedureRetriever(
        procedure_repository=procedure_repository,
        semantic_matcher=semantic_matcher,
        applicability_policy=ApplicabilityPolicy(),
    )

    result = retriever.retrieve(
        RetrievalQuery(
            task_description="database recovery",
            max_results=5,
        )
    )

    assert result.has_results
    assert result.total_candidates == 2
    assert len(result.procedures) == 2

    retrieved_ids = {
        item.version.id
        for item in result.procedures
    }

    assert retrieved_ids == {
        validated_version.id,
        candidate_version.id,
    }

    retrieved = next(
        item
        for item in result.procedures
        if item.version.id == validated_version.id
    )

    # Both retrieval channels should find the validated procedure.
    assert retrieved.keyword_rank is not None
    assert retrieved.semantic_rank is not None

    assert retrieved.rrf_score > 0

    # Applicability is assessed independently of ranking.
    assert retrieved.applicability is not None
    assert retrieved.applicability.decision == ReuseDecision.REUSE

    serialized = result.to_dict()

    assert serialized["total_candidates"] == 2
    assert (
        serialized["procedures"][0]["version"]
        == validated_version.version
    )
    assert (
        serialized["procedures"][0]["selection"] is None
        or "validation_status"
        in serialized["procedures"][0]["selection"]
    )

    prompt = result.to_prompt()

    assert "Database recovery" in prompt
    assert "Check database health." in prompt

    # Under-validation procedures are now visible in normal retrieval.
    assert candidate_procedure.name in prompt

    # Promote the candidate version and refresh the semantic index.
    promoted_candidate = replace(
        candidate_version,
        status=ProcedureVersionStatus.VALIDATED,
    )

    procedure_repository.update_version(promoted_candidate)
    semantic_matcher.refresh()

    # Both procedures should now be available for normal retrieval.
    promoted_matches = semantic_matcher.match(
        "database recovery",
        limit=5,
    )

    assert promoted_matches is not None
    assert len(promoted_matches) == 2

    promoted_ids = {
        match.procedure_version_id
        for match in promoted_matches
    }

    assert promoted_ids == {
        validated_version.id,
        candidate_version.id,
    }