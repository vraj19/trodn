import pytest

from trodn_core.diagnosis.models import (
    Diagnosis,
    Finding,
    FindingType,
)
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome, OutcomeStatus
from trodn_core.learning.models import LearningAction
from trodn_core.learning.policy import LearningPolicy
from trodn_core.procedures.models import (
    Procedure,
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)
from trodn_core.retrieval.models import (
    ApplicabilityAssessment,
    RetrievedProcedure,
    RetrievalResult,
    ReuseDecision,
)


def make_experience():
    return Experience(
        id="experience-1",
        agent_id="agent-1",
        task="Recover a PostgreSQL database",
        task_type="database_recovery",
    )


def make_outcome(
    experience,
    status=OutcomeStatus.SUCCESS,
):
    return Outcome(
        experience_id=experience.id,
        status=status,
    )


def make_finding(
    finding_type=FindingType.INEFFICIENCY,
):
    return Finding(
        finding_type=finding_type,
        code="repeated_tool_call",
        description="The same database query was executed repeatedly.",
        evidence_event_ids=("event-1", "event-2"),
    )


def make_diagnosis(
    experience,
    findings=(),
):
    return Diagnosis(
        experience_id=experience.id,
        summary="Execution analysis.",
        findings=tuple(findings),
        evaluator="rules-v1",
    )


def make_retrieved_procedure(decision):
    procedure = Procedure(
        id="procedure-1",
        name="Database recovery",
        description="Recover a PostgreSQL database.",
    )

    version = ProcedureVersion(
        id="version-1",
        procedure_id=procedure.id,
        version=1,
        status=ProcedureVersionStatus.VALIDATED,
        steps=(
            ProcedureStep(
                instruction="Restore the database from backup.",
            ),
        ),
        applicability=("PostgreSQL",),
    )

    return RetrievedProcedure(
        procedure=procedure,
        version=version,
        applicability=ApplicabilityAssessment(
            decision=decision,
            reasons=("Test applicability assessment.",),
        ),
    )


class FakeProcedureRetriever:
    def __init__(self, procedures=()):
        self.procedures = tuple(procedures)
        self.queries = []

    def retrieve(self, query):
        self.queries.append(query)

        return RetrievalResult(
            query=query,
            procedures=self.procedures,
            total_candidates=len(self.procedures),
        )


class TestLearningPolicy:
    def test_requests_llm_for_unexplained_failure(self):
        experience = make_experience()
        retriever = FakeProcedureRetriever()
        policy = LearningPolicy(retriever)

        decision = policy.assess(
            experience,
            make_outcome(experience, OutcomeStatus.FAILURE),
            make_diagnosis(experience),
        )

        assert decision.action == LearningAction.DIAGNOSE_WITH_LLM
        assert decision.allow_llm is True
        assert decision.experience_id == experience.id

    def test_requests_llm_for_unexplained_partial_success(self):
        experience = make_experience()
        policy = LearningPolicy(FakeProcedureRetriever())

        decision = policy.assess(
            experience,
            make_outcome(experience, OutcomeStatus.PARTIAL_SUCCESS),
            make_diagnosis(experience),
        )

        assert decision.action == LearningAction.DIAGNOSE_WITH_LLM

    def test_skips_unexplained_failure_when_llm_disabled(self):
        experience = make_experience()
        policy = LearningPolicy(
            FakeProcedureRetriever(),
            allow_llm=False,
        )

        decision = policy.assess(
            experience,
            make_outcome(experience, OutcomeStatus.FAILURE),
            make_diagnosis(experience),
        )

        assert decision.action == LearningAction.SKIP
        assert decision.allow_llm is False

    def test_extracts_when_failure_is_explained(self):
        experience = make_experience()
        retriever = FakeProcedureRetriever()
        policy = LearningPolicy(retriever)

        diagnosis = make_diagnosis(
            experience,
            findings=(make_finding(FindingType.FAILURE),),
        )

        decision = policy.assess(
            experience,
            make_outcome(experience, OutcomeStatus.FAILURE),
            diagnosis,
        )

        assert decision.action == LearningAction.EXTRACT
        assert decision.allow_llm is False
        assert len(retriever.queries) == 1

    def test_extracts_when_new_findings_have_no_applicable_procedure(self):
        experience = make_experience()
        retriever = FakeProcedureRetriever(
            procedures=(
                make_retrieved_procedure(ReuseDecision.NOT_APPLICABLE),
            )
        )
        policy = LearningPolicy(retriever)

        decision = policy.assess(
            experience,
            make_outcome(experience),
            make_diagnosis(
                experience,
                findings=(make_finding(),),
            ),
        )

        assert decision.action == LearningAction.EXTRACT

    def test_skips_when_existing_procedure_is_applicable(self):
        experience = make_experience()
        retriever = FakeProcedureRetriever(
            procedures=(
                make_retrieved_procedure(ReuseDecision.REUSE),
            )
        )
        policy = LearningPolicy(retriever)

        decision = policy.assess(
            experience,
            make_outcome(experience),
            make_diagnosis(
                experience,
                findings=(make_finding(),),
            ),
        )

        assert decision.action == LearningAction.SKIP
        assert any(
            "already applies" in reason
            for reason in decision.reasons
        )

    def test_does_not_extract_unexplained_failure_after_llm_attempt(self):
        experience = make_experience()
        retriever = FakeProcedureRetriever()
        policy = LearningPolicy(retriever)

        decision = policy.assess(
            experience,
            make_outcome(experience, OutcomeStatus.FAILURE),
            make_diagnosis(
                experience,
                findings=(make_finding(FindingType.INEFFICIENCY),),
            ),
            llm_attempted=True,
        )

        assert decision.action == LearningAction.SKIP
        assert retriever.queries == []

    def test_extracts_after_llm_explains_failure(self):
        experience = make_experience()
        retriever = FakeProcedureRetriever()
        policy = LearningPolicy(retriever)

        decision = policy.assess(
            experience,
            make_outcome(experience, OutcomeStatus.FAILURE),
            make_diagnosis(
                experience,
                findings=(make_finding(FindingType.FAILURE),),
            ),
            llm_attempted=True,
        )

        assert decision.action == LearningAction.EXTRACT

    def test_extracts_success_without_findings(self):
        experience = make_experience()
        retriever = FakeProcedureRetriever()
        policy = LearningPolicy(retriever)

        decision = policy.assess(
            experience,
            make_outcome(experience),
            make_diagnosis(experience),
        )

        assert decision.action == LearningAction.EXTRACT
        assert retriever.queries == []

    def test_retrieval_query_contains_task_and_findings(self):
        experience = make_experience()
        retriever = FakeProcedureRetriever()
        policy = LearningPolicy(retriever)

        diagnosis = make_diagnosis(
            experience,
            findings=(make_finding(),),
        )

        policy.assess(
            experience,
            make_outcome(experience),
            diagnosis,
        )

        query = retriever.queries[0]

        assert experience.task in query.task_description
        assert "repeated_tool_call" in query.task_description
        assert "repeated_tool_call" in query.context["finding_codes"]
        assert query.agent_id == experience.agent_id
        assert query.task_type == experience.task_type

    def test_rejects_outcome_for_another_experience(self):
        experience = make_experience()
        other_experience = Experience(
            id="experience-2",
            agent_id="agent-1",
            task="Other task",
        )

        policy = LearningPolicy(FakeProcedureRetriever())

        with pytest.raises(ValueError, match="outcome"):
            policy.assess(
                experience,
                make_outcome(other_experience),
                make_diagnosis(experience),
            )

    def test_rejects_diagnosis_for_another_experience(self):
        experience = make_experience()
        other_experience = Experience(
            id="experience-2",
            agent_id="agent-1",
            task="Other task",
        )

        policy = LearningPolicy(FakeProcedureRetriever())

        with pytest.raises(ValueError, match="diagnosis"):
            policy.assess(
                experience,
                make_outcome(experience),
                make_diagnosis(other_experience),
            )