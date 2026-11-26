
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
)
from trodn_core.retrieval.reranking import (
    DEFAULT_RRF_K,
    reciprocal_rank_fusion,
)
from trodn_core.retrieval.semantic import SemanticMatcher
from trodn_core.storage.repositories import ProcedureRepository


class HybridProcedureRetriever:
    """Retrieve validated procedures using keyword and semantic search."""

    def __init__(
        self,
        procedure_repository: ProcedureRepository,
        semantic_matcher: SemanticMatcher,
        applicability_policy: ApplicabilityPolicy | None = None,
        candidate_limit: int = 50,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        if candidate_limit < 1:
            raise ValueError("candidate_limit must be >= 1")
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")

        self.procedure_repository = procedure_repository
        self.semantic_matcher = semantic_matcher
        self.applicability_policy = (
            applicability_policy or ApplicabilityPolicy()
        )
        self.candidate_limit = candidate_limit
        self.rrf_k = rrf_k

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        """Retrieve, fuse, and assess relevant procedure versions."""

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
        results = []

        for item in ranked[:query.max_results]:
            retrieved = replace(
                item.procedure,
                rrf_score=item.rrf_score,
                keyword_rank=item.keyword_rank,
                semantic_rank=item.semantic_rank,
            )

            assessment = self.applicability_policy.assess(
                retrieved,
                query,
            )

            results.append(
                replace(
                    retrieved,
                    applicability=assessment,
                )
            )

        return RetrievalResult(
            query=query,
            procedures=tuple(results),
            total_candidates=total_candidates,
        )

    def _keyword_search(
        self,
        query: str,
        limit: int,
    ) -> tuple[RetrievedProcedure, ...]:
        """Retrieve and resolve BM25 results."""

        versions = self.procedure_repository.search(query, limit)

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
        """Retrieve and resolve FAISS results.

        None indicates an expected embedding-provider failure.
        In that case, keyword retrieval remains available.
        """

        matches = self.semantic_matcher.match(query, limit)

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
                results.append(retrieved)

        return tuple(results)

    def _resolve_version(
        self,
        version: ProcedureVersion,
    ) -> RetrievedProcedure | None:
        """Resolve a validated version into a complete retrieval object."""

        if version.status != ProcedureVersionStatus.VALIDATED:
            return None

        procedure = self.procedure_repository.get(version.procedure_id)

        if procedure is None:
            return None

        return RetrievedProcedure(
            procedure=procedure,
            version=version,
        )
