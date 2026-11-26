
from unittest.mock import MagicMock

import pytest

from trodn_core.procedures.models import (
    Procedure,
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)
from trodn_core.retrieval.hybrid_retriever import (
    HybridProcedureRetriever,
)
from trodn_core.retrieval.models import (
    ReuseDecision,
    RetrievalQuery,
)
from trodn_core.retrieval.semantic import SemanticMatch

pytestmark = pytest.mark.retrieval

def create_procedure(
    procedure_id: str = "procedure-1",
) -> Procedure:
    return Procedure(
        id=procedure_id,
        name="Database recovery",
        description="Recover a failed database service.",
    )


def create_version(
    procedure_id: str = "procedure-1",
    version_id: str = "version-1",
    status: ProcedureVersionStatus = ProcedureVersionStatus.VALIDATED,
) -> ProcedureVersion:
    return ProcedureVersion(
        id=version_id,
        procedure_id=procedure_id,
        version=1,
        status=status,
        steps=(
            ProcedureStep(
                instruction="Check database health.",
            ),
        ),
        applicability=("database recovery",),
    )


@pytest.fixture
def procedure_repository():
    return MagicMock()


@pytest.fixture
def semantic_matcher():
    return MagicMock()


@pytest.fixture
def retriever(procedure_repository, semantic_matcher):
    procedure_repository.search.return_value = ()
    semantic_matcher.match.return_value = ()

    return HybridProcedureRetriever(
        procedure_repository=procedure_repository,
        semantic_matcher=semantic_matcher,
    )


def test_retrieves_keyword_results(retriever, procedure_repository):
    procedure = create_procedure()
    version = create_version()

    procedure_repository.search.return_value = (version,)
    procedure_repository.get.return_value = procedure

    result = retriever.retrieve(
        RetrievalQuery(
            task_description="database recovery",
        )
    )

    assert result.has_results
    assert len(result.procedures) == 1
    assert result.procedures[0].version.id == version.id
    assert result.procedures[0].keyword_rank == 1
    assert result.procedures[0].semantic_rank is None
    assert (
        result.procedures[0].applicability.decision
        == ReuseDecision.REUSE
    )


def test_retrieves_semantic_results(
    retriever,
    procedure_repository,
    semantic_matcher,
):
    procedure = create_procedure()
    version = create_version()

    semantic_matcher.match.return_value = (
        SemanticMatch(
            procedure_version_id=version.id,
            similarity=0.95,
        ),
    )
    procedure_repository.get_version.return_value = version
    procedure_repository.get.return_value = procedure

    result = retriever.retrieve(
        RetrievalQuery(
            task_description="recover a failed database",
        )
    )

    assert result.has_results
    assert len(result.procedures) == 1
    assert result.procedures[0].version.id == version.id
    assert result.procedures[0].keyword_rank is None
    assert result.procedures[0].semantic_rank == 1


def test_fuses_keyword_and_semantic_results(
    retriever,
    procedure_repository,
    semantic_matcher,
):
    procedure = create_procedure()
    version = create_version()

    procedure_repository.search.return_value = (version,)
    procedure_repository.get_version.return_value = version
    procedure_repository.get.return_value = procedure

    semantic_matcher.match.return_value = (
        SemanticMatch(
            procedure_version_id=version.id,
            similarity=0.95,
        ),
    )

    result = retriever.retrieve(
        RetrievalQuery(
            task_description="database recovery",
        )
    )

    assert result.total_candidates == 1

    retrieved = result.procedures[0]

    assert retrieved.keyword_rank == 1
    assert retrieved.semantic_rank == 1
    assert retrieved.rrf_score == pytest.approx(2 / 61)


def test_falls_back_to_keyword_when_semantic_provider_fails(
    retriever,
    procedure_repository,
    semantic_matcher,
):
    procedure = create_procedure()
    version = create_version()

    procedure_repository.search.return_value = (version,)
    procedure_repository.get.return_value = procedure
    semantic_matcher.match.return_value = None

    result = retriever.retrieve(
        RetrievalQuery(
            task_description="database recovery",
        )
    )

    assert result.has_results
    assert result.procedures[0].keyword_rank == 1
    assert result.procedures[0].semantic_rank is None


def test_returns_empty_result_when_no_candidates(retriever):
    result = retriever.retrieve(
        RetrievalQuery(
            task_description="unknown task",
        )
    )

    assert not result.has_results
    assert result.total_candidates == 0


def test_skips_missing_semantic_versions(
    retriever,
    procedure_repository,
    semantic_matcher,
):
    semantic_matcher.match.return_value = (
        SemanticMatch(
            procedure_version_id="missing-version",
            similarity=0.9,
        ),
    )
    procedure_repository.get_version.return_value = None

    result = retriever.retrieve(
        RetrievalQuery(
            task_description="database recovery",
        )
    )

    assert not result.has_results
    assert result.total_candidates == 0


def test_skips_non_validated_versions(
    retriever,
    procedure_repository,
):
    version = create_version(
        status=ProcedureVersionStatus.DRAFT,
    )

    procedure_repository.search.return_value = (version,)

    result = retriever.retrieve(
        RetrievalQuery(
            task_description="database recovery",
        )
    )

    assert not result.has_results
    procedure_repository.get.assert_not_called()


def test_skips_versions_with_missing_procedures(
    retriever,
    procedure_repository,
):
    version = create_version()

    procedure_repository.search.return_value = (version,)
    procedure_repository.get.return_value = None

    result = retriever.retrieve(
        RetrievalQuery(
            task_description="database recovery",
        )
    )

    assert not result.has_results


def test_applies_max_results_after_fusion(
    retriever,
    procedure_repository,
    semantic_matcher,
):
    versions = tuple(
        create_version(
            procedure_id=f"procedure-{index}",
            version_id=f"version-{index}",
        )
        for index in range(3)
    )

    procedures = {
        f"procedure-{index}": create_procedure(
            procedure_id=f"procedure-{index}",
        )
        for index in range(3)
    }

    procedure_repository.search.return_value = versions
    procedure_repository.get.side_effect = (
        lambda procedure_id: procedures.get(procedure_id)
    )

    result = retriever.retrieve(
        RetrievalQuery(
            task_description="database recovery",
            max_results=2,
        )
    )

    assert len(result.procedures) == 2
    assert result.total_candidates == 3


def test_uses_candidate_limit_at_least_max_results(
    retriever,
    procedure_repository,
    semantic_matcher,
):
    retriever.candidate_limit = 2

    retriever.retrieve(
        RetrievalQuery(
            task_description="database recovery",
            max_results=10,
        )
    )

    procedure_repository.search.assert_called_once_with(
        "database recovery",
        10,
    )
    semantic_matcher.match.assert_called_once_with(
        "database recovery",
        10,
    )


@pytest.mark.parametrize(
    ("candidate_limit", "rrf_k"),
    [
        (0, 60),
        (50, 0),
    ],
)
def test_rejects_invalid_configuration(candidate_limit, rrf_k):
    with pytest.raises(ValueError):
        HybridProcedureRetriever(
            procedure_repository=MagicMock(),
            semantic_matcher=MagicMock(),
            candidate_limit=candidate_limit,
            rrf_k=rrf_k,
        )
