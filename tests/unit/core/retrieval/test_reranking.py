
import pytest
from dataclasses import replace
from trodn_core.procedures.models import (
    Procedure,
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)
from trodn_core.retrieval.models import RetrievedProcedure
from trodn_core.retrieval.reranking import reciprocal_rank_fusion


pytestmark = pytest.mark.retrieval


def make_result(procedure_id: str) -> RetrievedProcedure:
    procedure = Procedure(
        id=procedure_id,
        name=f"Procedure {procedure_id}",
        description="Test procedure",
    )

    version = ProcedureVersion(
        id=f"version-{procedure_id}",
        procedure_id=procedure_id,
        version=1,
        steps=(ProcedureStep(instruction="Execute procedure"),),
        status=ProcedureVersionStatus.VALIDATED,
    )

    return RetrievedProcedure(
        procedure=procedure,
        version=version,
        rrf_score=0.8,
    )


class TestReciprocalRankFusion:

    def test_combine_keyword_and_semantic_rankings(self):
        keyword = (
            make_result("a"),
            make_result("b"),
        )
        semantic = (
            make_result("b"),
            make_result("c"),
        )

        results = reciprocal_rank_fusion(keyword, semantic)

        assert len(results) == 3
        assert results[0].procedure.version.id == "version-b"
        assert results[0].keyword_rank == 2
        assert results[0].semantic_rank == 1

    def test_candidate_present_in_both_rankings_gets_both_scores(self):
        result = make_result("a")

        fused = reciprocal_rank_fusion(
            keyword_results=(result,),
            semantic_results=(result,),
        )

        assert len(fused) == 1
        assert fused[0].rrf_score == pytest.approx(
            2 / 61
        )

    def test_preserve_candidates_found_by_only_one_retriever(self):
        keyword = (make_result("a"),)
        semantic = (make_result("b"),)

        results = reciprocal_rank_fusion(keyword, semantic)

        assert len(results) == 2

    def test_empty_rankings_return_empty_result(self):
        assert reciprocal_rank_fusion((), ()) == ()

    def test_reject_invalid_k(self):
        with pytest.raises(ValueError, match="k must be >= 1"):
            reciprocal_rank_fusion((), (), k=0)

    def test_record_missing_retriever_rank_as_none(self):
        keyword = (make_result("a"),)

        results = reciprocal_rank_fusion(keyword, ())

        assert results[0].keyword_rank == 1
        assert results[0].semantic_rank is None

    def test_duplicate_candidates_are_counted_only_once_per_ranking(self):
        result_a = make_result("a")
        result_b = make_result("b")

        results = reciprocal_rank_fusion(
            keyword_results=(result_a, result_a, result_b),
            semantic_results=(),
        )

        assert len(results) == 2

        result_a_fused = next(
            item for item in results
            if item.procedure.version.id == "version-a"
        )
        result_b_fused = next(
            item for item in results
            if item.procedure.version.id == "version-b"
        )

        assert result_a_fused.keyword_rank == 1
        assert result_b_fused.keyword_rank == 3

        assert result_a_fused.rrf_score == pytest.approx(1 / 61)
        assert result_b_fused.rrf_score == pytest.approx(1 / 63)

    def test_ties_preserve_candidate_insertion_order(self):
        result_a = make_result("a")
        result_b = make_result("b")

        results = reciprocal_rank_fusion(
            keyword_results=(result_a, result_b),
            semantic_results=(),
            k=60,
        )

        assert [
            item.procedure.version.id for item in results
        ] == ["version-a", "version-b"]


    def test_rrf_preserves_semantic_similarity_for_duplicate_results(self):
        keyword_result = make_result("a")
        semantic_result = replace(
            make_result("a"),
            semantic_similarity=0.87,
        )

        fused = reciprocal_rank_fusion(
            keyword_results=(keyword_result,),
            semantic_results=(semantic_result,),
        )

        assert len(fused) == 1
        assert fused[0].procedure.semantic_similarity == 0.87
        assert fused[0].keyword_rank == 1
        assert fused[0].semantic_rank == 1

    def test_rrf_preserves_semantic_similarity_for_semantic_only_result(self):
        semantic_result = replace(
            make_result("a"),
            semantic_similarity=0.92,
        )

        fused = reciprocal_rank_fusion(
            keyword_results=(),
            semantic_results=(semantic_result,),
        )

        assert len(fused) == 1
        assert fused[0].procedure.semantic_similarity == 0.92
