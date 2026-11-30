
from dataclasses import replace

from trodn_core.procedures.models import (
    ProcedureVersion,
    ProcedureVersionStatus,
)

from trodn_core.retrieval.applicability import ApplicabilityPolicy
from trodn_core.retrieval.models import (
    RetrievedProcedure,
    RetrievalQuery,
    RetrievalResult,
    ReuseDecision,
)
from trodn_core.retrieval.reranking import (
    DEFAULT_RRF_K,
    reciprocal_rank_fusion,
)
from trodn_core.retrieval.reliability import get_reliability_stats
from trodn_core.retrieval.selection import (
    ReliabilityStats,
    SelectionPolicy,
)
from trodn_core.retrieval.semantic import SemanticMatcher
from trodn_core.storage.repositories import (
    DiagnosisRepository,
    ExecutionEventRepository,
    OutcomeRepository,
    ProcedureRepository,
)


class HybridProcedureRetriever:
    """Retrieve, assess, and select retrievable procedures."""

    RETRIEVABLE_STATUSES = (
        ProcedureVersionStatus.VALIDATED,
        ProcedureVersionStatus.UNDER_VALIDATION,
    )

    def __init__(
        self,
        procedure_repository: ProcedureRepository,
        semantic_matcher: SemanticMatcher,
        applicability_policy: ApplicabilityPolicy | None = None,
        candidate_limit: int = 50,
        rrf_k: int = DEFAULT_RRF_K,
        event_repository: ExecutionEventRepository | None = None,
        outcome_repository: OutcomeRepository | None = None,
        diagnosis_repository: DiagnosisRepository | None = None,
        selection_policy: SelectionPolicy | None = None,
    ) -> None:
        if candidate_limit < 1:
            raise ValueError("candidate_limit must be >= 1")

        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")

        repositories = (
            event_repository,
            outcome_repository,
            diagnosis_repository,
        )

        if any(repo is not None for repo in repositories) and not all(
            repo is not None for repo in repositories
        ):
            raise ValueError(
                "Event, outcome, and diagnosis repositories "
                "must be provided together"
            )

        self.procedure_repository = procedure_repository
        self.semantic_matcher = semantic_matcher

        self.applicability_policy = (
            applicability_policy or ApplicabilityPolicy()
        )

        self.candidate_limit = candidate_limit
        self.rrf_k = rrf_k

        self.event_repository = event_repository
        self.outcome_repository = outcome_repository
        self.diagnosis_repository = diagnosis_repository

        self.selection_policy = selection_policy or SelectionPolicy()

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """Retrieve, fuse, assess, and select procedure versions."""

        limit = max(self.candidate_limit, query.max_results)
        search_text = query.task_description

        keyword_results = self._keyword_search(search_text, limit)
        semantic_results = self._semantic_search(search_text, limit)

        ranked = reciprocal_rank_fusion(
            keyword_results,
            semantic_results,
            k=self.rrf_k,
        )

        total_candidates = len(ranked)

        # Apply applicability and retain one version per procedure.
        selected: dict[str, tuple[int, RetrievedProcedure]] = {}

        for rank_index, ranked_item in enumerate(ranked):
            retrieved = replace(
                ranked_item.procedure,
                rrf_score=ranked_item.rrf_score,
                keyword_rank=ranked_item.keyword_rank,
                semantic_rank=ranked_item.semantic_rank,
            )

            assessment = self.applicability_policy.assess(
                retrieved,
                query,
            )

            if assessment.decision == ReuseDecision.NOT_APPLICABLE:
                continue

            retrieved = replace(
                retrieved,
                applicability=assessment,
            )

            procedure_id = retrieved.procedure.id
            existing = selected.get(procedure_id)

            if (
                existing is None
                or retrieved.version.version > existing[1].version.version
            ):
                selected[procedure_id] = (rank_index, retrieved)

        # Preserve the original RRF ordering.
        ordered = sorted(
            selected.values(),
            key=lambda item: item[0],
        )

        candidates = tuple(
            retrieved for _, retrieved in ordered
        )

        # Add reliability evidence and selection assessments.
        candidates = self._apply_selection(candidates)

        results = candidates[:query.max_results]

        return RetrievalResult(
            query=query,
            procedures=results,
            total_candidates=total_candidates,
        )

    def _apply_selection(
        self,
        candidates: tuple[RetrievedProcedure, ...],
    ) -> tuple[RetrievedProcedure, ...]:
        """Attach reliability statistics and selection assessments."""

        if not candidates:
            return ()

        # Preserve compatibility when reliability repositories
        # have not been configured.
        if (
            self.event_repository is None
            or self.outcome_repository is None
            or self.diagnosis_repository is None
        ):
            return candidates

        version_ids = tuple(
            dict.fromkeys(
                item.version.id for item in candidates
            )
        )

        source_experience_ids = self._get_source_experience_ids(
            candidates
        )

        reliability_by_version = get_reliability_stats(
            procedure_version_ids=version_ids,
            event_repository=self.event_repository,
            outcome_repository=self.outcome_repository,
            source_experience_ids=source_experience_ids,
        )

        results = []

        for item in candidates:
            reliability = reliability_by_version.get(
                item.version.id,
                ReliabilityStats(),
            )

            assessment = self.selection_policy.assess(
                item,
                reliability,
            )

            results.append(
                replace(
                    item,
                    selection=assessment,
                )
            )

        return tuple(results)

    def _get_source_experience_ids(
        self,
        candidates: tuple[RetrievedProcedure, ...],
    ) -> dict[str, tuple[str, ...]]:
        """Resolve procedure source findings to source experiences."""

        source_experience_ids: dict[str, tuple[str, ...]] = {}
        for item in candidates:
            if item.version.source_experience_id:
                source_experience_ids[item.version.id] = (
                    item.version.source_experience_id,
                )

        if self.diagnosis_repository is None:
            return source_experience_ids

        finding_ids = tuple(
            dict.fromkeys(
                finding_id
                for item in candidates
                for finding_id in item.version.source_finding_ids
            )
        )

        if not finding_ids:
            return source_experience_ids

        diagnoses = self.diagnosis_repository.get_by_finding_ids(
            finding_ids
        )

        experience_by_finding: dict[str, str] = {}

        for diagnosis in diagnoses:
            for finding in diagnosis.findings:
                if finding.id in finding_ids:
                    experience_by_finding[finding.id] = (
                        diagnosis.experience_id
                    )

        for item in candidates:
            version_id = item.version.id
            experiences = {
                experience_by_finding[finding_id]
                for finding_id in item.version.source_finding_ids
                if finding_id in experience_by_finding
            }

            if item.version.source_experience_id:
                experiences.add(item.version.source_experience_id)

            source_experience_ids[version_id] = tuple(sorted(experiences))

        return source_experience_ids

    def _keyword_search(
        self,
        query: str,
        limit: int,
    ) -> tuple[RetrievedProcedure, ...]:
        """Retrieve and resolve BM25 results."""

        versions = self.procedure_repository.search(
            query,
            limit,
            statuses=self.RETRIEVABLE_STATUSES,
        )

        results = []
        seen_ids = set()

        for version in versions:
            if version.id in seen_ids:
                continue

            seen_ids.add(version.id)

            retrieved = self._resolve_version(version)

            if retrieved is not None:
                results.append(retrieved)

        return tuple(results)

    def _semantic_search(
        self,
        query: str,
        limit: int,
    ) -> tuple[RetrievedProcedure, ...]:
        """Retrieve and resolve semantic results.

        None indicates an expected embedding-provider failure.
        Keyword retrieval remains available in that case.
        """

        matches = self.semantic_matcher.match_candidates(query, limit)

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

            retrieved = self._resolve_version(version)

            if retrieved is not None:
                retrieved = replace(
                    retrieved,
                    semantic_similarity=match.similarity,
                )

                results.append(retrieved)

        return tuple(results)

    def _resolve_version(
        self,
        version: ProcedureVersion,
    ) -> RetrievedProcedure | None:
        """Resolve a retrievable version into a complete retrieval object."""

        if version.status not in self.RETRIEVABLE_STATUSES:
            return None

        procedure = self.procedure_repository.get(version.procedure_id)

        if procedure is None:
            return None

        return RetrievedProcedure(
            procedure=procedure,
            version=version,
        )
