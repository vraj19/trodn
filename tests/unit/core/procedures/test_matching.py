
import pytest
from types import SimpleNamespace

from trodn_core.procedures.extraction import ExtractionResult
from trodn_core.procedures.matching import (
    ProcedureMatch,
    ProcedureMatcher,
    HybridProcedureMatcher,
)
from trodn_core.procedures.models import (
    Procedure,
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)

pytestmark = pytest.mark.procedures


class FakeProcedureMatcher(ProcedureMatcher):
    def __init__(self, result=None):
        self.result = result

    def match(self, candidate, existing):
        return self.result


class FakeSemanticMatcher:
    def __init__(self, results=None):
        self.results = results
        self.queries = []

    def match_candidates(self, query, limit=100):
        self.queries.append((query, limit))
        return self.results


class FakeProcedureRepository:
    def __init__(self, versions=(), keyword_results=()):
        self.versions = {
            version.id: version
            for version in versions
        }
        self.keyword_results = keyword_results
        self.search_calls = []

    def search(self, query, limit, statuses=(
        ProcedureVersionStatus.VALIDATED,
    )):
        self.search_calls.append((query, limit, statuses))
        return self.keyword_results

    def get_version(self, version_id):
        return self.versions.get(version_id)


def make_existing_version(procedure, version_id, status):
    return SimpleNamespace(
        id=version_id,
        procedure_id=procedure.id,
        status=status,
    )


def make_semantic_match(version_id):
    return SimpleNamespace(
        procedure_version_id=version_id,
    )


def make_hybrid_matcher(
    versions=(),
    keyword_results=(),
    semantic_results=(),
    **kwargs,
):
    repository = FakeProcedureRepository(
        versions=versions,
        keyword_results=keyword_results,
    )
    semantic_matcher = FakeSemanticMatcher(semantic_results)

    matcher = HybridProcedureMatcher(
        procedure_repository=repository,
        semantic_matcher=semantic_matcher,
        **kwargs,
    )

    return matcher, repository, semantic_matcher


def make_candidate():
    procedure = Procedure(
        name="Recover from API failure",
        description="Retry failed API operations safely.",
    )
    version = ProcedureVersion(
        procedure_id=procedure.id,
        version=1,
        steps=(ProcedureStep("Check the API response"),),
    )
    return ExtractionResult(procedure=procedure, version=version)


def test_matcher_returns_matching_procedure():
    candidate = make_candidate()
    existing = Procedure(
        name="API recovery",
        description="Recover from transient API failures.",
    )
    expected = ProcedureMatch(
        procedure=existing,
        confidence=0.92,
        rationale="Same recovery strategy.",
    )

    matcher = FakeProcedureMatcher(expected)

    result = matcher.match(candidate, (existing,))

    assert result == expected
    assert result.procedure.id == existing.id


def test_matcher_returns_none_when_no_match_exists():
    candidate = make_candidate()
    matcher = FakeProcedureMatcher()

    result = matcher.match(candidate, ())

    assert result is None


@pytest.mark.parametrize(
    "confidence",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
    ],
)
def test_match_confidence_rejects_invalid_values(confidence):
    procedure = Procedure(
        name="API recovery",
        description="Recover from API failures.",
    )

    with pytest.raises(ValueError):
        ProcedureMatch(
            procedure=procedure,
            confidence=confidence,
        )


@pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
def test_match_confidence_accepts_valid_values(confidence):
    procedure = Procedure(
        name="API recovery",
        description="Recover from API failures.",
    )

    result = ProcedureMatch(
        procedure=procedure,
        confidence=confidence,
    )

    assert result.confidence == confidence


def test_hybrid_matcher_uses_bm25_and_semantic_search():
    candidate = make_candidate()

    existing = Procedure(
        name="API recovery",
        description="Recover from transient API failures.",
    )

    version = make_existing_version(
        existing,
        "version-1",
        ProcedureVersionStatus.VALIDATED,
    )

    matcher, repository, semantic = make_hybrid_matcher(
        versions=(version,),
        keyword_results=(version,),
        semantic_results=(make_semantic_match(version.id),),
    )

    result = matcher.match(candidate, (existing,))

    assert result is not None
    assert result.procedure.id == existing.id
    assert result.confidence == pytest.approx(1.0)

    assert repository.search_calls[0][2] == (
        ProcedureVersionStatus.VALIDATED,
        ProcedureVersionStatus.UNDER_VALIDATION,
    )

    assert len(semantic.queries) == 1


def test_hybrid_matcher_can_match_under_validation_version():
    candidate = make_candidate()

    existing = Procedure(
        name="API recovery",
        description="Recover from transient API failures.",
    )

    version = make_existing_version(
        existing,
        "version-1",
        ProcedureVersionStatus.UNDER_VALIDATION,
    )

    matcher, _, _ = make_hybrid_matcher(
        versions=(version,),
        keyword_results=(version,),
        semantic_results=(make_semantic_match(version.id),),
    )

    result = matcher.match(candidate, (existing,))

    assert result is not None
    assert result.procedure.id == existing.id


def test_hybrid_matcher_returns_none_without_existing_procedures():
    matcher, repository, semantic = make_hybrid_matcher()

    result = matcher.match(make_candidate(), ())

    assert result is None
    assert repository.search_calls == []
    assert semantic.queries == []


def test_hybrid_matcher_returns_none_when_no_candidates_exist():
    existing = Procedure(
        name="API recovery",
        description="Recover from API failures.",
    )

    matcher, _, _ = make_hybrid_matcher()

    result = matcher.match(make_candidate(), (existing,))

    assert result is None


def test_hybrid_matcher_uses_keyword_results_when_semantic_fails():
    candidate = make_candidate()

    existing = Procedure(
        name="API recovery",
        description="Recover from transient API failures.",
    )

    version = make_existing_version(
        existing,
        "version-1",
        ProcedureVersionStatus.VALIDATED,
    )

    matcher, _, _ = make_hybrid_matcher(
        versions=(version,),
        keyword_results=(version,),
        semantic_results=None,
    )

    result = matcher.match(candidate, (existing,))

    assert result is not None
    assert result.procedure.id == existing.id
    assert result.confidence == pytest.approx(0.5)


def test_hybrid_matcher_ignores_procedures_outside_existing_set():
    candidate = make_candidate()

    existing = Procedure(
        name="API recovery",
        description="Recover from API failures.",
    )

    unrelated = Procedure(
        name="Database maintenance",
        description="Maintain database indexes.",
    )

    version = make_existing_version(
        unrelated,
        "version-1",
        ProcedureVersionStatus.VALIDATED,
    )

    matcher, _, _ = make_hybrid_matcher(
        versions=(version,),
        keyword_results=(version,),
        semantic_results=(make_semantic_match(version.id),),
    )

    assert matcher.match(candidate, (existing,)) is None


def test_hybrid_matcher_ignores_ineligible_versions():
    candidate = make_candidate()

    existing = Procedure(
        name="API recovery",
        description="Recover from API failures.",
    )

    version = make_existing_version(
        existing,
        "version-1",
        ProcedureVersionStatus.DRAFT,
    )

    matcher, _, _ = make_hybrid_matcher(
        versions=(version,),
        keyword_results=(version,),
        semantic_results=(make_semantic_match(version.id),),
    )

    assert matcher.match(candidate, (existing,)) is None


def test_hybrid_matcher_collapses_multiple_versions_of_same_procedure():
    candidate = make_candidate()

    existing = Procedure(
        name="API recovery",
        description="Recover from transient API failures.",
    )

    version_one = make_existing_version(
        existing,
        "version-1",
        ProcedureVersionStatus.VALIDATED,
    )
    version_two = make_existing_version(
        existing,
        "version-2",
        ProcedureVersionStatus.UNDER_VALIDATION,
    )

    matcher, _, _ = make_hybrid_matcher(
        versions=(version_one, version_two),
        keyword_results=(version_one, version_two),
        semantic_results=(
            make_semantic_match("version-1"),
            make_semantic_match("version-2"),
        ),
    )

    result = matcher.match(candidate, (existing,))

    assert result is not None
    assert result.procedure.id == existing.id


def test_hybrid_matcher_rejects_ambiguous_procedures():
    candidate = make_candidate()

    first = Procedure(
        name="API recovery",
        description="Recover from transient API failures.",
    )
    second = Procedure(
        name="API failure handling",
        description="Handle failed API requests.",
    )

    first_version = make_existing_version(
        first,
        "version-1",
        ProcedureVersionStatus.VALIDATED,
    )
    second_version = make_existing_version(
        second,
        "version-2",
        ProcedureVersionStatus.VALIDATED,
    )

    matcher, _, _ = make_hybrid_matcher(
        versions=(first_version, second_version),
        keyword_results=(first_version, second_version),
        semantic_results=(
            make_semantic_match("version-1"),
            make_semantic_match("version-2"),
        ),
        ambiguity_margin=0.05,
    )

    assert matcher.match(candidate, (first, second)) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"candidate_limit": 0},
        {"candidate_limit": -1},
        {"candidate_limit": True},
        {"candidate_limit": 1.5},
        {"rrf_k": 0},
        {"rrf_k": -1},
        {"rrf_k": True},
        {"rrf_k": 1.5},
        {"min_confidence": -0.1},
        {"min_confidence": 1.1},
        {"min_confidence": float("nan")},
        {"min_confidence": float("inf")},
        {"min_confidence": float("-inf")},
        {"min_confidence": True},
        {"ambiguity_margin": -0.1},
        {"ambiguity_margin": 1.1},
        {"ambiguity_margin": float("nan")},
        {"ambiguity_margin": float("inf")},
        {"ambiguity_margin": float("-inf")},
        {"ambiguity_margin": True},
    ],
)
def test_hybrid_matcher_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        HybridProcedureMatcher(
            procedure_repository=FakeProcedureRepository(),
            semantic_matcher=FakeSemanticMatcher(),
            **kwargs,
        )


def test_hybrid_matcher_accepts_valid_configuration():
    matcher, _, _ = make_hybrid_matcher(
        candidate_limit=10,
        rrf_k=60,
        min_confidence=0.45,
        ambiguity_margin=0.05,
    )

    assert matcher.candidate_limit == 10
    assert matcher.rrf_k == 60
    assert matcher.min_confidence == 0.45
    assert matcher.ambiguity_margin == 0.05
