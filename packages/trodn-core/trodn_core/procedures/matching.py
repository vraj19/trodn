
from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import isfinite

from trodn_core.procedures.extraction import ExtractionResult
from trodn_core.procedures.models import (
    Procedure,
    ProcedureVersion,
    ProcedureVersionStatus,
)
from trodn_core.retrieval.models import RetrievedProcedure
from trodn_core.retrieval.reranking import (
    DEFAULT_RRF_K,
    reciprocal_rank_fusion,
)
from trodn_core.retrieval.semantic import SemanticMatcher
from trodn_core.retrieval.text import build_procedure_text
from trodn_core.storage.repositories import ProcedureRepository

def _validate_score(name: str, value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    
@dataclass(frozen=True, slots=True)
class ProcedureMatch:
    """An existing procedure selected for a candidate."""

    procedure: Procedure
    confidence: float
    rationale: str | None = None

    def __post_init__(self) -> None:
        _validate_score("confidence", self.confidence)


class ProcedureMatcher(ABC):
    """Matches an extracted candidate against existing procedures."""

    @abstractmethod
    def match(
        self,
        candidate: ExtractionResult,
        existing: tuple[Procedure, ...],
    ) -> ProcedureMatch | None:
        """Return a match, or None when a new procedure should be created."""
        raise NotImplementedError


class HybridProcedureMatcher(ProcedureMatcher):
    """Match extracted procedures using BM25, semantic search, and RRF."""

    MATCHABLE_STATUSES = (
        ProcedureVersionStatus.VALIDATED,
        ProcedureVersionStatus.UNDER_VALIDATION,
    )

    def __init__(
        self,
        procedure_repository: ProcedureRepository,
        semantic_matcher: SemanticMatcher,
        candidate_limit: int = 50,
        rrf_k: int = DEFAULT_RRF_K,
        min_confidence: float = 0.45,
        ambiguity_margin: float = 0.05,
    ) -> None:
        if (
            isinstance(candidate_limit, bool)
            or not isinstance(candidate_limit, int)
            or candidate_limit < 1
        ):
            raise ValueError("candidate_limit must be a positive integer")

        if (
            isinstance(rrf_k, bool)
            or not isinstance(rrf_k, int)
            or rrf_k < 1
        ):
            raise ValueError("rrf_k must be a positive integer")

        _validate_score("min_confidence", min_confidence)
        _validate_score("ambiguity_margin", ambiguity_margin)

        self.procedure_repository = procedure_repository
        self.semantic_matcher = semantic_matcher
        self.candidate_limit = candidate_limit
        self.rrf_k = rrf_k
        self.min_confidence = min_confidence
        self.ambiguity_margin = ambiguity_margin

    def match(
        self,
        candidate: ExtractionResult,
        existing: tuple[Procedure, ...],
    ) -> ProcedureMatch | None:
        """Find the best sufficiently confident existing procedure."""

        if not existing:
            return None

        existing_by_id = {
            procedure.id: procedure
            for procedure in existing
        }

        search_text = build_procedure_text(
            candidate.procedure,
            candidate.version,
        )

        keyword_results = self._keyword_search(
            search_text,
            existing_by_id,
        )
        semantic_results = self._semantic_search(
            search_text,
            existing_by_id,
        )

        ranked = reciprocal_rank_fusion(
            keyword_results,
            semantic_results,
            k=self.rrf_k,
        )

        if not ranked:
            return None

        # Collapse versions belonging to the same procedure identity.
        procedure_scores: dict[str, float] = {}

        for item in ranked:
            procedure_id = item.procedure.procedure.id

            procedure_scores[procedure_id] = max(
                procedure_scores.get(procedure_id, 0.0),
                item.rrf_score,
            )

        ranked_procedures = sorted(
            procedure_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        best_id, best_rrf_score = ranked_procedures[0]

        confidence = self._normalise_rrf_score(best_rrf_score)

        if confidence < self.min_confidence:
            return None

        if len(ranked_procedures) > 1:
            second_confidence = self._normalise_rrf_score(
                ranked_procedures[1][1]
            )

            if confidence - second_confidence < self.ambiguity_margin:
                return None

        return ProcedureMatch(
            procedure=existing_by_id[best_id],
            confidence=confidence,
            rationale=(
                "Selected using combined BM25 and semantic rankings "
                "with reciprocal rank fusion."
            ),
        )

    def _keyword_search(
        self,
        query: str,
        existing: dict[str, Procedure],
    ) -> tuple[RetrievedProcedure, ...]:
        """Retrieve matchable procedure versions using BM25."""

        versions = self.procedure_repository.search(
            query,
            self.candidate_limit,
            statuses=self.MATCHABLE_STATUSES,
        )

        results = []
        seen_ids = set()

        for version in versions:
            if version.id in seen_ids:
                continue

            seen_ids.add(version.id)

            retrieved = self._resolve_version(version, existing)

            if retrieved is not None:
                results.append(retrieved)

        return tuple(results)

    def _semantic_search(
        self,
        query: str,
        existing: dict[str, Procedure],
    ) -> tuple[RetrievedProcedure, ...]:
        """Retrieve matchable procedure versions using semantic search."""

        matches = self.semantic_matcher.match_candidates(
            query,
            self.candidate_limit,
        )

        if matches is None:
            return ()

        results = []
        seen_ids = set()

        for match in matches:
            version_id = match.procedure_version_id

            if version_id in seen_ids:
                continue

            seen_ids.add(version_id)

            version = self.procedure_repository.get_version(version_id)

            if version is None:
                continue

            retrieved = self._resolve_version(version, existing)

            if retrieved is not None:
                results.append(retrieved)

        return tuple(results)

    def _resolve_version(
        self,
        version: ProcedureVersion,
        existing: dict[str, Procedure],
    ) -> RetrievedProcedure | None:
        """Resolve an eligible version belonging to an existing procedure."""

        if version.status not in self.MATCHABLE_STATUSES:
            return None

        procedure = existing.get(version.procedure_id)

        if procedure is None:
            return None

        return RetrievedProcedure(
            procedure=procedure,
            version=version,
        )

    def _normalise_rrf_score(self, score: float) -> float:
        """Normalize RRF against the theoretical two-list maximum."""

        maximum_score = 2.0 / (self.rrf_k + 1)

        return min(1.0, score / maximum_score)
