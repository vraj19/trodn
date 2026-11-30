
from dataclasses import dataclass
from enum import Enum
from math import isfinite, sqrt

from trodn_core.procedures.models import ProcedureVersionStatus
from trodn_core.retrieval.models import (
    RetrievedProcedure,
    ReuseDecision,
)


class SelectionTier(str, Enum):
    """How strongly the selection policy recommends consuming a procedure."""

    USE = "use"
    SUGGEST = "suggest"
    IGNORE = "ignore"


@dataclass(frozen=True, slots=True)
class SelectionWeights:
    relevance: float = 0.50
    reliability: float = 0.30
    applicability: float = 0.20

    def __post_init__(self) -> None:
        weights = (
            self.relevance,
            self.reliability,
            self.applicability,
        )

        if any(
            weight < 0 or not isfinite(weight)
            for weight in weights
        ):
            raise ValueError("Selection weights must be finite and >= 0")

        if sum(weights) <= 0:
            raise ValueError("At least one selection weight must be > 0")


@dataclass(frozen=True, slots=True)
class DecisionThresholds:
    use: float = 0.85
    suggest: float = 0.65

    def __post_init__(self) -> None:
        if not 0.0 <= self.suggest <= self.use <= 1.0:
            raise ValueError(
                "Thresholds must satisfy 0 <= suggest <= use <= 1"
            )


@dataclass(frozen=True, slots=True)
class ApplicabilityMultipliers:
    reuse: float = 1.00
    review: float = 0.80
    explore: float = 0.65

    def __post_init__(self) -> None:
        values = (self.reuse, self.review, self.explore)

        if any(
            not isfinite(value) or not 0.0 <= value <= 1.0
            for value in values
        ):
            raise ValueError(
                "Applicability multipliers must be finite and between 0 and 1"
            )


@dataclass(frozen=True, slots=True)
class ReliabilityPrior:
    """Beta prior expressed as a baseline success rate and strength."""

    baseline: float = 0.50
    strength: float = 2.0

    def __post_init__(self) -> None:
        if (
            not isfinite(self.baseline)
            or not 0.0 < self.baseline < 1.0
        ):
            raise ValueError("Prior baseline must be between 0 and 1")

        if not isfinite(self.strength) or self.strength <= 0:
            raise ValueError("Prior strength must be finite and > 0")


@dataclass(frozen=True, slots=True)
class ReliabilityStats:
    successes: int = 0
    runs: int = 0
    failures: int = 0
    partial: int = 0
    excluded: int = 0

    def __post_init__(self) -> None:
        for name in (
            "successes",
            "runs",
            "failures",
            "partial",
            "excluded",
        ):
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    f"{name} must be a non-negative integer"
                )

        if self.successes + self.failures + self.partial != self.runs:
            raise ValueError(
                "runs must equal successes + failures + partial"
            )

    @property
    def success_rate(self) -> float:
        if self.runs == 0:
            return 0.0

        return self.successes / self.runs


@dataclass(frozen=True, slots=True)
class ReliabilityEstimate:
    mean: float
    lower_bound: float
    runs: int


@dataclass(frozen=True, slots=True)
class SelectionAssessment:
    score: float
    relevance_score: float
    reliability_score: float
    applicability_score: float
    validation_status: ProcedureVersionStatus
    suggested_decision: ReuseDecision
    tier: SelectionTier
    reliability_mean: float
    reliability_lower_bound: float
    reliability_runs: int
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SelectionPolicy:
    weights: SelectionWeights = SelectionWeights()
    thresholds: DecisionThresholds = DecisionThresholds()
    applicability_multipliers: ApplicabilityMultipliers = (
        ApplicabilityMultipliers()
    )
    reliability_prior: ReliabilityPrior = ReliabilityPrior()
    min_reuse_runs: int = 5
    min_relevance_score: float = 0.50
    keyword_bonus: float = 0.05
    confidence_z: float = 1.645

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_reuse_runs, bool)
            or not isinstance(self.min_reuse_runs, int)
            or self.min_reuse_runs < 0
        ):
            raise ValueError("min_reuse_runs must be a non-negative integer")

        if (
            not isfinite(self.min_relevance_score)
            or not 0.0 <= self.min_relevance_score <= 1.0
        ):
            raise ValueError(
                "min_relevance_score must be between 0 and 1"
            )

        if (
            not isfinite(self.keyword_bonus)
            or not 0.0 <= self.keyword_bonus <= 1.0
        ):
            raise ValueError("keyword_bonus must be between 0 and 1")

        if not isfinite(self.confidence_z) or self.confidence_z < 0:
            raise ValueError("confidence_z must be finite and >= 0")

    def assess(
        self,
        retrieved: RetrievedProcedure,
        reliability: ReliabilityStats | None = None,
    ) -> SelectionAssessment:
        reliability = reliability or ReliabilityStats()

        applicability_decision = (
            retrieved.applicability.decision
            if retrieved.applicability is not None
            else ReuseDecision.EXPLORE
        )

        # Hard eligibility gate: an inapplicable procedure is never scored
        # or recommended for use.
        if applicability_decision == ReuseDecision.NOT_APPLICABLE:
            return SelectionAssessment(
                score=0.0,
                relevance_score=0.0,
                reliability_score=0.0,
                applicability_score=0.0,
                validation_status=retrieved.version.status,
                suggested_decision=ReuseDecision.EXPLORE,
                tier=SelectionTier.IGNORE,
                reliability_mean=0.0,
                reliability_lower_bound=0.0,
                reliability_runs=reliability.runs,
                reasons=(
                    "Procedure is not applicable to the requested task.",
                    "Selection stopped by the applicability hard gate.",
                ),
            )

        relevance = self._relevance_score(retrieved)
        reliability_estimate = self._reliability_estimate(reliability)
        applicability = self._applicability_score(retrieved)

        weights = self.weights
        total_weight = (
            weights.relevance
            + weights.reliability
            + weights.applicability
        )

        # Use the lower confidence bound for ranking, not the posterior mean.
        score = (
            weights.relevance * relevance
            + weights.reliability * reliability_estimate.lower_bound
            + weights.applicability * applicability
        ) / total_weight

        tier = self._tier(score)
        reasons: list[str] = []

        if relevance < self.min_relevance_score:
            tier = SelectionTier.IGNORE
            reasons.append(
                "Relevance is below the configured minimum."
            )

        if (
            tier == SelectionTier.USE
            and reliability.runs < self.min_reuse_runs
        ):
            tier = SelectionTier.SUGGEST
            reasons.append(
                "Insufficient application history for a USE recommendation."
            )

        # Applicability can make a score-based recommendation more cautious,
        # but can never make it more permissive.
        if applicability_decision in (
            ReuseDecision.REVIEW,
            ReuseDecision.EXPLORE,
        ):
            if tier == SelectionTier.USE:
                tier = SelectionTier.SUGGEST

            if applicability_decision == ReuseDecision.REVIEW:
                reasons.append(
                    "Applicability assessment requires review."
                )
            else:
                reasons.append(
                    "Applicability has not been fully established."
                )

        if reliability.runs == 0:
            reasons.append(
                "No attributed application history is available."
            )
        else:
            reasons.append(
                f"Reliability estimate uses {reliability.runs} attributed runs."
            )

        reasons.append(
            f"Posterior mean success rate: "
            f"{reliability_estimate.mean:.3f}; "
            f"lower confidence bound: "
            f"{reliability_estimate.lower_bound:.3f}."
        )

        return SelectionAssessment(
            score=score,
            relevance_score=relevance,
            reliability_score=reliability_estimate.lower_bound,
            applicability_score=applicability,
            validation_status=retrieved.version.status,
            suggested_decision=self._decision(tier),
            tier=tier,
            reliability_mean=reliability_estimate.mean,
            reliability_lower_bound=reliability_estimate.lower_bound,
            reliability_runs=reliability_estimate.runs,
            reasons=tuple(reasons),
        )

    def _relevance_score(
        self,
        retrieved: RetrievedProcedure,
    ) -> float:
        semantic = retrieved.semantic_similarity

        if semantic is None:
            if retrieved.keyword_rank is None:
                return 0.0

            # Reciprocal-rank fallback for keyword-only retrieval.
            return min(1.0, 1.0 / retrieved.keyword_rank)

        if not isfinite(semantic):
            raise ValueError("semantic_similarity must be finite")

        score = max(0.0, min(1.0, semantic))

        if retrieved.keyword_rank is not None:
            score += self.keyword_bonus

        return min(1.0, score)

    def _reliability_estimate(
        self,
        stats: ReliabilityStats,
    ) -> ReliabilityEstimate:
        alpha = (
            self.reliability_prior.baseline
            * self.reliability_prior.strength
        )
        beta = (
            (1.0 - self.reliability_prior.baseline)
            * self.reliability_prior.strength
        )

        posterior_alpha = alpha + stats.successes
        posterior_beta = beta + stats.failures + stats.partial
        posterior_total = posterior_alpha + posterior_beta

        mean = posterior_alpha / posterior_total

        variance = (
            posterior_alpha
            * posterior_beta
            / (
                posterior_total
                * posterior_total
                * (posterior_total + 1.0)
            )
        )

        lower_bound = max(
            0.0,
            mean - self.confidence_z * sqrt(variance),
        )

        return ReliabilityEstimate(
            mean=mean,
            lower_bound=lower_bound,
            runs=stats.runs,
        )

    def _applicability_score(
        self,
        retrieved: RetrievedProcedure,
    ) -> float:
        decision = (
            retrieved.applicability.decision
            if retrieved.applicability is not None
            else ReuseDecision.EXPLORE
        )

        multipliers = self.applicability_multipliers

        if decision == ReuseDecision.REUSE:
            return multipliers.reuse

        if decision == ReuseDecision.REVIEW:
            return multipliers.review

        if decision == ReuseDecision.EXPLORE:
            return multipliers.explore

        if decision == ReuseDecision.NOT_APPLICABLE:
            return 0.0

        raise ValueError(
            f"Unsupported applicability decision: {decision}"
        )

    def _tier(self, score: float) -> SelectionTier:
        if score >= self.thresholds.use:
            return SelectionTier.USE

        if score >= self.thresholds.suggest:
            return SelectionTier.SUGGEST

        return SelectionTier.IGNORE

    @staticmethod
    def _decision(tier: SelectionTier) -> ReuseDecision:
        if tier == SelectionTier.USE:
            return ReuseDecision.REUSE

        if tier == SelectionTier.SUGGEST:
            return ReuseDecision.REVIEW

        return ReuseDecision.EXPLORE
