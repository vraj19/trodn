
from datetime import datetime, timezone

import pytest

from trodn_core.procedures.models import (
    Procedure,
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)
from trodn_core.retrieval.models import (
    RetrievalQuery,
    RetrievedProcedure,
    RetrievalResult,
)

pytestmark = pytest.mark.retrieval


def make_procedure():
    return Procedure(
        id="procedure-1",
        name="Research verification",
        description="Verify research sources before summarizing.",
    )


def make_version(procedure_id="procedure-1"):
    return ProcedureVersion(
        id="version-1",
        procedure_id=procedure_id,
        version=1,
        steps=(
            ProcedureStep(
                id="step-1",
                instruction="Verify the primary source.",
            ),
        ),
        status=ProcedureVersionStatus.VALIDATED,
        applicability=("Research tasks",),
        preconditions=("Source material is available",),
        warnings=("Avoid unverified secondary sources",),
        source_finding_ids=("finding-1",),
    )


class TestRetrievalQuery:

    def test_create_query_with_required_fields(self):
        query = RetrievalQuery(
            task_description="Research company financial performance",
        )

        assert query.task_description == (
            "Research company financial performance"
        )
        assert query.agent_id is None
        assert query.task_type is None
        assert query.context == {}
        assert query.max_results == 5

    def test_create_query_with_optional_fields(self):
        query = RetrievalQuery(
            task_description="Research company financial performance",
            agent_id="research-agent",
            task_type="financial_research",
            context={"company": "Example Corp"},
            max_results=3,
        )

        assert query.agent_id == "research-agent"
        assert query.task_type == "financial_research"
        assert query.context == {"company": "Example Corp"}
        assert query.max_results == 3

    def test_reject_empty_task_description(self):
        with pytest.raises(ValueError, match="task_description"):
            RetrievalQuery(task_description="")

    def test_reject_whitespace_task_description(self):
        with pytest.raises(ValueError, match="task_description"):
            RetrievalQuery(task_description="   ")

    @pytest.mark.parametrize("agent_id", ["", "   "])
    def test_reject_empty_agent_id(self, agent_id):
        with pytest.raises(ValueError, match="agent_id"):
            RetrievalQuery(
                task_description="Research",
                agent_id=agent_id,
            )

    @pytest.mark.parametrize("task_type", ["", "   "])
    def test_reject_empty_task_type(self, task_type):
        with pytest.raises(ValueError, match="task_type"):
            RetrievalQuery(
                task_description="Research",
                task_type=task_type,
            )

    @pytest.mark.parametrize("max_results", [0, -1])
    def test_reject_invalid_max_results(self, max_results):
        with pytest.raises(ValueError, match="max_results"):
            RetrievalQuery(
                task_description="Research",
                max_results=max_results,
            )

    def test_context_is_copied(self):
        context = {"company": "Example Corp"}

        query = RetrievalQuery(
            task_description="Research",
            context=context,
        )

        context["company"] = "Another Corp"

        assert query.context["company"] == "Example Corp"


class TestRetrievedProcedure:

    def test_create_retrieved_procedure(self):
        procedure = make_procedure()
        version = make_version()

        retrieved = RetrievedProcedure(
            procedure=procedure,
            version=version,
            rrf_score=0.85,
            keyword_rank=1,
            semantic_rank=2,
        )

        assert retrieved.procedure == procedure
        assert retrieved.version == version
        assert retrieved.rrf_score == 0.85
        assert retrieved.keyword_rank == 1
        assert retrieved.semantic_rank == 2
        assert retrieved.applicability is None

    def test_retrieved_at_defaults_to_utc(self):
        retrieved = RetrievedProcedure(
            procedure=make_procedure(),
            version=make_version(),
            rrf_score=0.8,
        )

        assert isinstance(retrieved.retrieved_at, datetime)
        assert retrieved.retrieved_at.tzinfo == timezone.utc

    def test_accept_explicit_retrieved_at(self):
        timestamp = datetime(
            2026, 11, 14, 10, 0, tzinfo=timezone.utc
        )

        retrieved = RetrievedProcedure(
            procedure=make_procedure(),
            version=make_version(),
            rrf_score=0.8,
            retrieved_at=timestamp,
        )

        assert retrieved.retrieved_at == timestamp

    def test_reject_version_from_another_procedure(self):
        with pytest.raises(
            ValueError,
            match="does not belong to procedure",
        ):
            RetrievedProcedure(
                procedure=make_procedure(),
                version=make_version("another-procedure"),
                rrf_score=0.8,
            )

    @pytest.mark.parametrize("score", [-0.1, 1.1])
    def test_reject_invalid_rrf_score(self, score):
        with pytest.raises(ValueError, match="rrf_score"):
            RetrievedProcedure(
                procedure=make_procedure(),
                version=make_version(),
                rrf_score=score,
            )

    def test_accept_boundary_rrf_scores(self):
        for score in (0.0, 1.0):
            retrieved = RetrievedProcedure(
                procedure=make_procedure(),
                version=make_version(),
                rrf_score=score,
            )

            assert retrieved.rrf_score == score


class TestRetrievalResult:

    def test_create_empty_result(self):
        query = RetrievalQuery(
            task_description="Research financial performance",
        )

        result = RetrievalResult(query=query)

        assert result.query == query
        assert result.procedures == ()
        assert result.total_candidates == 0
        assert result.has_results is False

    def test_create_result_with_procedures(self):
        query = RetrievalQuery(
            task_description="Research financial performance",
        )

        retrieved = RetrievedProcedure(
            procedure=make_procedure(),
            version=make_version(),
            rrf_score=0.9,
        )

        result = RetrievalResult(
            query=query,
            procedures=(retrieved,),
            total_candidates=3,
        )

        assert result.query == query
        assert len(result.procedures) == 1
        assert result.procedures[0] == retrieved
        assert result.total_candidates == 3
        assert result.has_results is True

    def test_convert_procedures_to_tuple(self):
        query = RetrievalQuery(task_description="Research")

        retrieved = RetrievedProcedure(
            procedure=make_procedure(),
            version=make_version(),
            rrf_score=0.9,
        )

        result = RetrievalResult(
            query=query,
            procedures=[retrieved],
            total_candidates=1,
        )

        assert isinstance(result.procedures, tuple)

    def test_reject_total_candidates_smaller_than_results(self):
        query = RetrievalQuery(task_description="Research")

        retrieved = RetrievedProcedure(
            procedure=make_procedure(),
            version=make_version(),
            rrf_score=0.9,
        )

        with pytest.raises(ValueError, match="total_candidates"):
            RetrievalResult(
                query=query,
                procedures=(retrieved,),
                total_candidates=0,
            )

    def test_allow_more_candidates_than_returned_procedures(self):
        query = RetrievalQuery(task_description="Research")

        retrieved = RetrievedProcedure(
            procedure=make_procedure(),
            version=make_version(),
            rrf_score=0.9,
        )

        result = RetrievalResult(
            query=query,
            procedures=(retrieved,),
            total_candidates=10,
        )

        assert result.total_candidates == 10
