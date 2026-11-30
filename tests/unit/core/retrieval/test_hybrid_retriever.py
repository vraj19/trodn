
from unittest.mock import MagicMock

import pytest
from dataclasses import replace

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
from trodn_core.retrieval.selection import ReliabilityStats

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
    semantic_matcher.match_candidates.return_value = ()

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

    semantic_matcher.match_candidates.return_value = (
        SemanticMatch(
            procedure_version_id=version.id,
            similarity=0.95,
        ),
    )
    procedure_repository.get_version.return_value = version
    procedure_repository.get.return_value = procedure

    result = retriever.retrieve(
        RetrievalQuery(
            task_description="database recovery",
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

    semantic_matcher.match_candidates.return_value = (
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
    semantic_matcher.match_candidates.return_value = None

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
    semantic_matcher.match_candidates.return_value = (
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


def test_skips_non_retrievable_versions(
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
        statuses=(
            ProcedureVersionStatus.VALIDATED,
            ProcedureVersionStatus.UNDER_VALIDATION,
        ),
    )
    semantic_matcher.match_candidates.assert_called_once_with(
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


def test_applies_applicability_assessment_before_max_results(
    retriever,
    procedure_repository,
):
    inapplicable_version = replace(
        create_version(
            procedure_id="procedure-1",
            version_id="version-1",
        ),
        applicability=("mysql recovery",),
    )

    applicable_version = create_version(
        procedure_id="procedure-2",
        version_id="version-2",
    )

    procedures = {
        "procedure-1": create_procedure("procedure-1"),
        "procedure-2": create_procedure("procedure-2"),
    }

    procedure_repository.search.return_value = (
        inapplicable_version,
        applicable_version,
    )
    procedure_repository.get.side_effect = (
        lambda procedure_id: procedures.get(procedure_id)
    )

    result = retriever.retrieve(
        RetrievalQuery(
            task_description="database recovery",
            max_results=1,
        )
    )

    assert len(result.procedures) == 1
    assert result.procedures[0].version.id == "version-1"
    assert (
        result.procedures[0].applicability.decision
        == ReuseDecision.EXPLORE
    )
    assert result.total_candidates == 2

def test_returns_latest_validated_version_per_procedure(
    retriever,
    procedure_repository,
):
    procedure = create_procedure()

    older_version = create_version(
        version_id="version-1",
    )

    newer_version = replace(
        create_version(version_id="version-2"),
        version=2,
    )

    procedure_repository.search.return_value = (
        older_version,
        newer_version,
    )
    procedure_repository.get.return_value = procedure

    result = retriever.retrieve(
        RetrievalQuery(
            task_description="database recovery",
        )
    )

    assert len(result.procedures) == 1
    assert result.procedures[0].version.id == "version-2"
    assert result.procedures[0].version.version == 2

def test_deduplicates_keyword_and_semantic_results(
    retriever,
    procedure_repository,
    semantic_matcher,
):
    procedure = create_procedure()
    version = create_version()

    procedure_repository.search.return_value = (version,)
    procedure_repository.get_version.return_value = version
    procedure_repository.get.return_value = procedure

    semantic_matcher.match_candidates.return_value = (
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

    assert len(result.procedures) == 1
    assert result.total_candidates == 1
    assert result.procedures[0].version.id == version.id
    assert result.procedures[0].keyword_rank == 1
    assert result.procedures[0].semantic_rank == 1



def create_reliability_retriever(
    procedure_repository,
    semantic_matcher,
    event_repository=None,
    outcome_repository=None,
    diagnosis_repository=None,
):
    return HybridProcedureRetriever(
        procedure_repository=procedure_repository,
        semantic_matcher=semantic_matcher,
        event_repository=event_repository or MagicMock(),
        outcome_repository=outcome_repository or MagicMock(),
        diagnosis_repository=diagnosis_repository or MagicMock(),
    )


def configure_semantic_candidate(
    procedure_repository,
    semantic_matcher,
    procedure=None,
    version=None,
):
    procedure = procedure or create_procedure()
    version = version or create_version()

    procedure_repository.get_version.return_value = version
    procedure_repository.get.return_value = procedure

    semantic_matcher.match_candidates.return_value = (
        SemanticMatch(
            procedure_version_id=version.id,
            similarity=0.95,
        ),
    )

    return procedure, version


def test_attaches_reliability_assessment(
    procedure_repository,
    semantic_matcher,
    monkeypatch,
):
    from trodn_core.retrieval import hybrid_retriever

    procedure, version = configure_semantic_candidate(
        procedure_repository,
        semantic_matcher,
    )

    stats = ReliabilityStats(
        successes=8,
        failures=2,
        runs=10,
    )

    reliability_call = MagicMock(
        return_value={version.id: stats}
    )

    monkeypatch.setattr(
        hybrid_retriever,
        "get_reliability_stats",
        reliability_call,
    )

    retriever = create_reliability_retriever(
        procedure_repository,
        semantic_matcher,
    )

    result = retriever.retrieve(
        RetrievalQuery(task_description="database recovery")
    )

    assert len(result.procedures) == 1

    retrieved = result.procedures[0]

    assert retrieved.selection is not None
    assert (
        retrieved.selection.validation_status
        == ProcedureVersionStatus.VALIDATED
    )
    assert retrieved.selection.reliability_runs == 10
    assert retrieved.selection.reliability_mean > 0.5

    reliability_call.assert_called_once()

    call_kwargs = reliability_call.call_args.kwargs

    assert call_kwargs["procedure_version_ids"] == (version.id,)


def test_direct_source_experience_is_added_to_reliability_attribution(
    procedure_repository,
    semantic_matcher,
    monkeypatch,
):
    from trodn_core.retrieval import hybrid_retriever

    version = replace(
        create_version(),
        source_experience_id="success-source-experience",
    )

    procedure, version = configure_semantic_candidate(
        procedure_repository,
        semantic_matcher,
        version=version,
    )

    reliability_call = MagicMock(return_value={})
    monkeypatch.setattr(
        hybrid_retriever,
        "get_reliability_stats",
        reliability_call,
    )

    retriever = HybridProcedureRetriever(
        procedure_repository=procedure_repository,
        semantic_matcher=semantic_matcher,
        event_repository=MagicMock(),
        outcome_repository=MagicMock(),
        diagnosis_repository=MagicMock(),
    )

    result = retriever.retrieve(
        RetrievalQuery(task_description="database recovery")
    )

    assert result.has_results
    call_kwargs = reliability_call.call_args.kwargs
    assert call_kwargs["source_experience_ids"] == {
        version.id: ("success-source-experience",)
    }


def test_excludes_source_experiences_from_reliability_attribution(
    procedure_repository,
    semantic_matcher,
    monkeypatch,
):
    from trodn_core.retrieval import hybrid_retriever

    version = replace(
        create_version(),
        source_finding_ids=("finding-1",),
    )

    procedure, version = configure_semantic_candidate(
        procedure_repository,
        semantic_matcher,
        version=version,
    )

    finding = MagicMock()
    finding.id = "finding-1"

    diagnosis = MagicMock()
    diagnosis.experience_id = "source-experience-1"
    diagnosis.findings = (finding,)

    diagnosis_repository = MagicMock()
    diagnosis_repository.get_by_finding_ids.return_value = (
        diagnosis,
    )

    reliability_call = MagicMock(return_value={})

    monkeypatch.setattr(
        hybrid_retriever,
        "get_reliability_stats",
        reliability_call,
    )

    retriever = HybridProcedureRetriever(
        procedure_repository=procedure_repository,
        semantic_matcher=semantic_matcher,
        event_repository=MagicMock(),
        outcome_repository=MagicMock(),
        diagnosis_repository=diagnosis_repository,
    )

    result = retriever.retrieve(
        RetrievalQuery(task_description="database recovery")
    )

    assert result.has_results

    diagnosis_repository.get_by_finding_ids.assert_called_once_with(
        ("finding-1",)
    )

    call_kwargs = reliability_call.call_args.kwargs

    assert call_kwargs["source_experience_ids"] == {
        version.id: ("source-experience-1",)
    }


def test_selection_is_attached_when_no_historical_usage_exists(
    procedure_repository,
    semantic_matcher,
    monkeypatch,
):
    from trodn_core.retrieval import hybrid_retriever

    configure_semantic_candidate(
        procedure_repository,
        semantic_matcher,
    )

    monkeypatch.setattr(
        hybrid_retriever,
        "get_reliability_stats",
        MagicMock(return_value={}),
    )

    retriever = create_reliability_retriever(
        procedure_repository,
        semantic_matcher,
    )

    result = retriever.retrieve(
        RetrievalQuery(task_description="database recovery")
    )

    assert result.has_results

    retrieved = result.procedures[0]

    assert retrieved.selection is not None
    assert (
        retrieved.selection.validation_status
        == ProcedureVersionStatus.VALIDATED
    )
    assert retrieved.selection.reliability_runs == 0


def test_retrieval_without_reliability_repositories_remains_supported(
    retriever,
    procedure_repository,
    semantic_matcher,
):
    configure_semantic_candidate(
        procedure_repository,
        semantic_matcher,
    )

    result = retriever.retrieve(
        RetrievalQuery(task_description="database recovery")
    )

    assert result.has_results
    assert result.procedures[0].selection is None


def test_rejects_partial_reliability_repository_configuration():
    with pytest.raises(
        ValueError,
        match="must be provided together",
    ):
        HybridProcedureRetriever(
            procedure_repository=MagicMock(),
            semantic_matcher=MagicMock(),
            event_repository=MagicMock(),
        )
