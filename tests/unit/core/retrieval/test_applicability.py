
import pytest

from trodn_core.procedures.models import (
    Procedure,
    ProcedureStep,
    ProcedureVersion,
)
from trodn_core.retrieval.applicability import (
    ApplicabilityPolicy,
    ReuseDecision,
)
from trodn_core.retrieval.models import (
    RetrievalQuery,
    RetrievedProcedure,
)


pytestmark = pytest.mark.retrieval


def make_retrieved(
    applicability=("PostgreSQL",),
    preconditions=(),
    constraints=(),
    warnings=(),
):
    procedure = Procedure(
        id="procedure-1",
        name="Database recovery",
        description="Recover a failed database.",
    )

    version = ProcedureVersion(
        id="version-1",
        procedure_id=procedure.id,
        version=1,
        steps=(
            ProcedureStep(
                instruction="Restore the database from backup.",
            ),
        ),
        applicability=applicability,
        preconditions=preconditions,
        constraints=constraints,
        warnings=warnings,
    )

    return RetrievedProcedure(
        procedure=procedure,
        version=version,
        rrf_score=0.9,
    )


class TestApplicabilityPolicy:

    def test_reuse_when_applicability_matches(self):
        policy = ApplicabilityPolicy()

        result = policy.assess(
            make_retrieved(),
            RetrievalQuery(
                task_description="Recover a PostgreSQL database",
            ),
        )

        assert result.decision == ReuseDecision.REUSE

    def test_not_applicable_when_applicability_does_not_match(self):
        policy = ApplicabilityPolicy()

        result = policy.assess(
            make_retrieved(),
            RetrievalQuery(
                task_description="Recover a MySQL database",
            ),
        )

        assert result.decision == ReuseDecision.NOT_APPLICABLE

    def test_explore_when_applicability_is_missing(self):
        policy = ApplicabilityPolicy()

        result = policy.assess(
            make_retrieved(applicability=()),
            RetrievalQuery(
                task_description="Recover a PostgreSQL database",
            ),
        )

        assert result.decision == ReuseDecision.EXPLORE

    def test_explore_when_precondition_is_not_confirmed(self):
        policy = ApplicabilityPolicy()

        result = policy.assess(
            make_retrieved(
                preconditions=("Backup available",),
            ),
            RetrievalQuery(
                task_description="Recover a PostgreSQL database",
            ),
        )

        assert result.decision == ReuseDecision.EXPLORE
        assert any(
            "Backup available" in reason
            for reason in result.reasons
        )

    def test_reuse_when_precondition_is_confirmed_in_context(self):
        policy = ApplicabilityPolicy()

        result = policy.assess(
            make_retrieved(
                preconditions=("Backup available",),
            ),
            RetrievalQuery(
                task_description="Recover a PostgreSQL database",
                context={"backup_status": "Backup available"},
            ),
        )

        assert result.decision == ReuseDecision.REUSE

    def test_review_when_constraints_exist(self):
        policy = ApplicabilityPolicy()

        result = policy.assess(
            make_retrieved(
                constraints=("Read-only backup",),
            ),
            RetrievalQuery(
                task_description="Recover a PostgreSQL database",
            ),
        )

        assert result.decision == ReuseDecision.REVIEW

    def test_reuse_when_warnings_exist(self):
        policy = ApplicabilityPolicy()

        result = policy.assess(
            make_retrieved(
                warnings=("Avoid production writes",),
            ),
            RetrievalQuery(
                task_description="Recover a PostgreSQL database",
            ),
        )

        assert result.decision == ReuseDecision.REUSE
        assert any(
            "Avoid production writes" in reason
            for reason in result.reasons
        )

    def test_not_applicable_takes_priority_over_constraints(self):
        policy = ApplicabilityPolicy()

        result = policy.assess(
            make_retrieved(
                applicability=("PostgreSQL",),
                constraints=("Read-only backup",),
                warnings=("Requires human approval",),
            ),
            RetrievalQuery(
                task_description="Recover a MySQL database",
            ),
        )

        assert result.decision == ReuseDecision.NOT_APPLICABLE

    def test_not_applicable_takes_priority_over_warnings(self):
        policy = ApplicabilityPolicy()

        result = policy.assess(
            make_retrieved(
                applicability=("PostgreSQL",),
                warnings=("Requires human approval",),
            ),
            RetrievalQuery(
                task_description="Recover a MySQL database",
            ),
        )

        assert result.decision == ReuseDecision.NOT_APPLICABLE

    def test_explore_when_applicability_missing_even_with_warnings(self):
        policy = ApplicabilityPolicy()

        result = policy.assess(
            make_retrieved(
                applicability=(),
                warnings=("Requires human approval",),
            ),
            RetrievalQuery(
                task_description="Recover a PostgreSQL database",
            ),
        )

        assert result.decision == ReuseDecision.EXPLORE

    def test_review_when_applicability_matches_and_constraints_exist(
        self,
    ):
        policy = ApplicabilityPolicy()

        result = policy.assess(
            make_retrieved(
                applicability=("PostgreSQL",),
                constraints=("Read-only backup",),
            ),
            RetrievalQuery(
                task_description="Recover a PostgreSQL database",
            ),
        )

        assert result.decision == ReuseDecision.REVIEW
