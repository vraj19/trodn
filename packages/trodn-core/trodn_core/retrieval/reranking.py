
from dataclasses import dataclass, replace

from trodn_core.retrieval.models import RetrievedProcedure


DEFAULT_RRF_K = 60


@dataclass(frozen=True, slots=True)
class RerankedProcedure:
    """A procedure ranked using reciprocal rank fusion."""

    procedure: RetrievedProcedure
    rrf_score: float
    keyword_rank: int | None = None
    semantic_rank: int | None = None


def reciprocal_rank_fusion(
    keyword_results: tuple[RetrievedProcedure, ...],
    semantic_results: tuple[RetrievedProcedure, ...],
    k: int = DEFAULT_RRF_K,
) -> tuple[RerankedProcedure, ...]:
    """Fuse keyword and semantic rankings using reciprocal rank fusion.

    Preserves semantic similarity when a procedure appears in both
    result sets, regardless of which result set is processed first.
    """

    if k < 1:
        raise ValueError("k must be >= 1")

    scores: dict[str, float] = {}
    candidates: dict[str, RetrievedProcedure] = {}
    keyword_ranks: dict[str, int] = {}
    semantic_ranks: dict[str, int] = {}

    for rank, result in enumerate(keyword_results, start=1):
        version_id = result.version.id

        if version_id in keyword_ranks:
            continue

        candidates[version_id] = result
        keyword_ranks[version_id] = rank
        scores[version_id] = scores.get(version_id, 0.0) + (
            1.0 / (k + rank)
        )

    for rank, result in enumerate(semantic_results, start=1):
        version_id = result.version.id

        if version_id in semantic_ranks:
            continue

        existing = candidates.get(version_id)

        if existing is None:
            candidates[version_id] = result
        else:
            candidates[version_id] = replace(
                existing,
                semantic_similarity=result.semantic_similarity,
            )

        semantic_ranks[version_id] = rank
        scores[version_id] = scores.get(version_id, 0.0) + (
            1.0 / (k + rank)
        )

    ranked = [
        RerankedProcedure(
            procedure=candidates[version_id],
            rrf_score=score,
            keyword_rank=keyword_ranks.get(version_id),
            semantic_rank=semantic_ranks.get(version_id),
        )
        for version_id, score in scores.items()
    ]

    ranked.sort(
        key=lambda item: item.rrf_score,
        reverse=True,
    )

    return tuple(ranked)
