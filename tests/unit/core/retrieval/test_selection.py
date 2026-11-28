
import pytest

from trodn_core.retrieval.models import (
    ApplicabilityAssessment,
    RetrievedProcedure,
    ReuseDecision,
)
from trodn_core.retrieval.selection import (
    ApplicabilityMultipliers,
    DecisionThresholds,
    ReliabilityPrior,
    ReliabilityStats,
    SelectionPolicy,
    SelectionTier,
    SelectionWeights,
)

pytestmark = pytest.mark.retrieval


def make_retrieved(
    *,
    semantic_similarity: float | None = 0.9,
    keyword_rank: int | None = 1,
    applicability: ReuseDecision = ReuseDecision.REUSE,
) -> RetrievedProcedure:
    from trodn_core.procedures.models import (
        Procedure,
        ProcedureVersion,
        ProcedureStep,
    )

    procedure = Procedure(
        name="Database recovery",
        description="Recover a failed database",
    )

    version = ProcedureVersion(
        procedure_id=procedure.id,
        version=1,
        steps=(ProcedureStep(instruction="Check database health"),),
    )

    return RetrievedProcedure(
        procedure=procedure,
        version=version,
        semantic_similarity=semantic_similarity,
        keyword_rank=keyword_rank,
        applicability=ApplicabilityAssessment(
            decision=applicability
        ),
    )


def test_reliability_prior_controls_zero_run_estimate() -> None:
    policy = SelectionPolicy(
        reliability_prior=ReliabilityPrior(
            baseline=0.70,
            strength=4,
        )
    )

    estimate = policy._reliability_estimate(ReliabilityStats())

    assert estimate.mean == pytest.approx(0.70)
    assert estimate.runs == 0
    assert estimate.lower_bound < estimate.mean


def test_bayesian_reliability_smooths_small_sample() -> None:
    policy = SelectionPolicy(
        reliability_prior=ReliabilityPrior(
            baseline=0.50,
            strength=2,
        )
    )

    estimate = policy._reliability_estimate(
        ReliabilityStats(successes=2, failures=0, runs=2)
    )

    assert estimate.mean == pytest.approx(0.75)
    assert estimate.lower_bound < estimate.mean


def test_bayesian_reliability_for_larger_sample() -> None:
    policy = SelectionPolicy()

    estimate = policy._reliability_estimate(
        ReliabilityStats(
            successes=90,
            failures=10,
            runs=100,
        )
    )

    assert estimate.mean == pytest.approx(91 / 102)
    assert estimate.lower_bound < estimate.mean
    assert estimate.runs == 100


def test_reliability_lower_bound_increases_with_more_successful_runs() -> None:
    policy = SelectionPolicy()

    small = policy._reliability_estimate(
        ReliabilityStats(successes=8, failures=2, runs=10)
    )
    large = policy._reliability_estimate(
        ReliabilityStats(successes=80, failures=20, runs=100)
    )

    assert large.lower_bound > small.lower_bound


def test_reliability_stats_reject_invalid_counts() -> None:
    with pytest.raises(ValueError):
        ReliabilityStats(successes=3, runs=2)

    with pytest.raises(ValueError):
        ReliabilityStats(successes=-1, runs=2)


def test_relevance_uses_semantic_similarity_and_small_keyword_bonus() -> None:
    retrieved = make_retrieved(
        semantic_similarity=0.92,
        keyword_rank=5,
    )

    score = SelectionPolicy()._relevance_score(retrieved)

    assert score == pytest.approx(0.97)


def test_relevance_uses_semantic_score_without_keyword_match() -> None:
    retrieved = make_retrieved(
        semantic_similarity=0.73,
        keyword_rank=None,
    )

    assert SelectionPolicy()._relevance_score(retrieved) == 0.73


def test_keyword_only_relevance_uses_reciprocal_rank():
    retrieved = make_retrieved(semantic_similarity=None,keyword_rank=3)

    assert SelectionPolicy()._relevance_score(retrieved) == pytest.approx(
        1 / 3
    )


def test_relevance_is_zero_without_retrieval_signals() -> None:
    retrieved = make_retrieved(
        semantic_similarity=None,
        keyword_rank=None,
    )

    assert SelectionPolicy()._relevance_score(retrieved) == 0.0


def test_relevance_clamps_semantic_score() -> None:
    retrieved = make_retrieved(
        semantic_similarity=1.2,
        keyword_rank=None,
    )

    assert SelectionPolicy()._relevance_score(retrieved) == 1.0


def test_retrieved_procedure_rejects_non_finite_semantic_score() -> None:
    with pytest.raises(ValueError, match="semantic_similarity must be finite"):
        make_retrieved(
            semantic_similarity=float("nan"),
            keyword_rank=None,
        )


@pytest.mark.parametrize(
    ("decision", "expected"),
    [
        (ReuseDecision.REUSE, 1.0),
        (ReuseDecision.REVIEW, 0.8),
        (ReuseDecision.EXPLORE, 0.65),
        (ReuseDecision.NOT_APPLICABLE, 0.0),
    ],
)
def test_applicability_multiplier(
    decision: ReuseDecision,
    expected: float,
) -> None:
    retrieved = make_retrieved(applicability=decision)

    assert (
        SelectionPolicy()._applicability_score(retrieved)
        == expected
    )


def test_not_applicable_is_rejected_before_scoring() -> None:
    retrieved = make_retrieved(
        semantic_similarity=1.0,
        keyword_rank=1,
        applicability=ReuseDecision.NOT_APPLICABLE,
    )

    assessment = SelectionPolicy().assess(
        retrieved,
        ReliabilityStats(successes=100, runs=100),
    )

    assert assessment.score == 0.0
    assert assessment.tier == SelectionTier.IGNORE
    assert assessment.suggested_decision == ReuseDecision.EXPLORE
    assert any("hard gate" in reason for reason in assessment.reasons)


def test_selection_score_uses_reliability_lower_bound() -> None:
    retrieved = make_retrieved(
        semantic_similarity=0.9,
        keyword_rank=None,
        applicability=ReuseDecision.REUSE,
    )

    policy = SelectionPolicy()
    stats = ReliabilityStats(
        successes=8,
        failures=2,
        runs=10,
    )

    assessment = policy.assess(retrieved, stats)
    estimate = policy._reliability_estimate(stats)

    expected = (
        0.50 * 0.9
        + 0.30 * estimate.lower_bound
        + 0.20 * 1.0
    )

    assert assessment.score == pytest.approx(expected)
    assert assessment.relevance_score == 0.9
    assert assessment.reliability_score == pytest.approx(
        estimate.lower_bound
    )
    assert assessment.reliability_mean == pytest.approx(
        estimate.mean
    )
    assert assessment.reliability_runs == 10
    assert assessment.applicability_score == 1.0


def test_selection_suggests_use_with_sufficient_reliable_history() -> None:
    retrieved = make_retrieved(
        semantic_similarity=1.0,
        keyword_rank=1,
        applicability=ReuseDecision.REUSE,
    )

    assessment = SelectionPolicy().assess(
        retrieved,
        ReliabilityStats(successes=100, runs=100),
    )

    assert assessment.tier == SelectionTier.USE
    assert assessment.suggested_decision == ReuseDecision.REUSE


def test_minimum_run_requirement_prevents_use() -> None:
    retrieved = make_retrieved(
        semantic_similarity=1.0,
        keyword_rank=1,
    )

    policy = SelectionPolicy(min_reuse_runs=10)

    assessment = policy.assess(
        retrieved,
        ReliabilityStats(successes=4, runs=4),
    )

    assert assessment.tier == SelectionTier.SUGGEST
    assert assessment.suggested_decision == ReuseDecision.REVIEW
    assert any("Insufficient application history" in reason
               for reason in assessment.reasons)


def test_selection_suggests_review_between_thresholds() -> None:
    policy = SelectionPolicy(
        weights=SelectionWeights(
            relevance=1.0,
            reliability=0.0,
            applicability=0.0,
        ),
        min_relevance_score=0.0,
    )

    retrieved = make_retrieved(
        semantic_similarity=0.75,
        keyword_rank=None,
    )

    assessment = policy.assess(retrieved)

    assert assessment.tier == SelectionTier.SUGGEST
    assert assessment.suggested_decision == ReuseDecision.REVIEW


def test_selection_suggests_ignore_below_threshold() -> None:
    policy = SelectionPolicy(
        weights=SelectionWeights(
            relevance=1.0,
            reliability=0.0,
            applicability=0.0,
        ),
        min_relevance_score=0.0,
    )

    retrieved = make_retrieved(
        semantic_similarity=0.4,
        keyword_rank=None,
    )

    assessment = policy.assess(retrieved)

    assert assessment.tier == SelectionTier.IGNORE
    assert assessment.suggested_decision == ReuseDecision.EXPLORE


def test_relevance_floor_prevents_use() -> None:
    policy = SelectionPolicy(
        weights=SelectionWeights(
            relevance=0.0,
            reliability=0.0,
            applicability=1.0,
        ),
        min_relevance_score=0.6,
    )

    retrieved = make_retrieved(
        semantic_similarity=0.4,
        keyword_rank=None,
    )

    assessment = policy.assess(
        retrieved,
        ReliabilityStats(successes=100, runs=100),
    )

    assert assessment.tier == SelectionTier.IGNORE
    assert any("below the configured minimum" in reason
               for reason in assessment.reasons)


def test_review_applicability_caps_use_recommendation() -> None:
    retrieved = make_retrieved(
        semantic_similarity=1.0,
        keyword_rank=1,
        applicability=ReuseDecision.REVIEW,
    )

    assessment = SelectionPolicy().assess(
        retrieved,
        ReliabilityStats(successes=100, runs=100),
    )

    assert assessment.tier == SelectionTier.SUGGEST
    assert assessment.suggested_decision == ReuseDecision.REVIEW


def test_explore_applicability_caps_use_recommendation() -> None:
    retrieved = make_retrieved(
        semantic_similarity=1.0,
        keyword_rank=1,
        applicability=ReuseDecision.EXPLORE,
    )

    assessment = SelectionPolicy().assess(
        retrieved,
        ReliabilityStats(successes=100, runs=100),
    )

    assert assessment.tier == SelectionTier.SUGGEST
    assert assessment.suggested_decision == ReuseDecision.REVIEW


def test_custom_thresholds_are_respected() -> None:
    policy = SelectionPolicy(
        weights=SelectionWeights(
            relevance=1.0,
            reliability=0.0,
            applicability=0.0,
        ),
        thresholds=DecisionThresholds(
            use=0.95,
            suggest=0.75,
        ),
        min_relevance_score=0.0,
    )

    retrieved = make_retrieved(
        semantic_similarity=0.9,
        keyword_rank=None,
    )

    assessment = policy.assess(retrieved)

    assert assessment.tier == SelectionTier.SUGGEST


def test_invalid_thresholds_are_rejected() -> None:
    with pytest.raises(ValueError):
        DecisionThresholds(use=0.6, suggest=0.8)


def test_invalid_weights_are_rejected() -> None:
    with pytest.raises(ValueError):
        SelectionWeights(
            relevance=0.0,
            reliability=0.0,
            applicability=0.0,
        )


def test_invalid_reliability_prior_is_rejected() -> None:
    with pytest.raises(ValueError):
        ReliabilityPrior(baseline=1.0)

    with pytest.raises(ValueError):
        ReliabilityPrior(strength=0)


def test_invalid_selection_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        SelectionPolicy(min_reuse_runs=-1)

    with pytest.raises(ValueError):
        SelectionPolicy(min_relevance_score=1.5)


def test_custom_applicability_multipliers_are_supported() -> None:
    policy = SelectionPolicy(
        applicability_multipliers=ApplicabilityMultipliers(
            reuse=1.0,
            review=0.7,
            explore=0.4,
        )
    )

    retrieved = make_retrieved(
        applicability=ReuseDecision.REVIEW
    )

    assert policy._applicability_score(retrieved) == 0.7
