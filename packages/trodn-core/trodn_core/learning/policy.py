
from trodn_core.diagnosis.models import (
    Diagnosis,
    FindingSource,
    FindingType,
)
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import (
    Outcome,
    OutcomeStatus,
)
from trodn_core.learning.models import (
    LearningAction,
    LearningDecision,
)
from trodn_core.retrieval.models import (
    ReuseDecision,
    RetrievalQuery,
)
from trodn_core.retrieval.retriever import ProcedureRetriever


class LearningPolicy:
    """Decide whether an experience warrants procedural learning."""

    def __init__(
        self,
        procedure_retriever: ProcedureRetriever,
        allow_llm: bool = True,
        max_existing_procedures: int = 5,
    ) -> None:
        if not isinstance(allow_llm, bool):
            raise ValueError("allow_llm must be a boolean")

        if (
            isinstance(max_existing_procedures, bool)
            or not isinstance(max_existing_procedures, int)
            or max_existing_procedures < 1
        ):
            raise ValueError("max_existing_procedures must be >= 1")

        self.procedure_retriever = procedure_retriever
        self.allow_llm = allow_llm
        self.max_existing_procedures = max_existing_procedures

    def assess(
        self,
        experience: Experience,
        outcome: Outcome,
        diagnosis: Diagnosis,
        *,
        llm_attempted: bool = False,
    ) -> LearningDecision:
        """Assess whether an experience should produce procedural knowledge."""

        self._validate_inputs(experience, outcome, diagnosis)

        if not isinstance(llm_attempted, bool):
            raise ValueError("llm_attempted must be a boolean")

        failure_outcome = outcome.status in (
            OutcomeStatus.FAILURE,
            OutcomeStatus.PARTIAL_SUCCESS,
        )

        # execution_error confirms that an error occurred, but does not
        # explain its underlying cause.
        has_failure_explanation = any(
            finding.finding_type == FindingType.FAILURE
            and not (
                finding.source == FindingSource.OBSERVED
                and finding.code == "execution_error"
            )
            for finding in diagnosis.findings
        )

        # A failed execution without an explanatory finding needs
        # deeper diagnosis before deciding whether extraction is justified.
        if failure_outcome and not has_failure_explanation:
            if not llm_attempted and self.allow_llm:
                return self._decision(
                    experience.id,
                    LearningAction.DIAGNOSE_WITH_LLM,
                    allow_llm=True,
                    reasons=(
                        "The execution failed or partially succeeded.",
                        "Rule-based diagnosis did not explain the failure.",
                        "LLM-assisted diagnosis may identify additional evidence.",
                    ),
                )

            return self._decision(
                experience.id,
                LearningAction.SKIP,
                reasons=(
                    "The execution failure remains unexplained.",
                    "No further diagnosis is available for this learning cycle.",
                ),
            )

        if not diagnosis.findings:
            # Success-based extraction possible if outcome is successful
            if outcome.status == OutcomeStatus.SUCCESS:
                return self._decision(
                    experience.id,
                    LearningAction.EXTRACT,
                    reasons=(
                        "No diagnostic findings, but execution succeeded.",
                        "Success-based extraction may identify reusable patterns.",
                    ),
                )

            # Cannot extract from failure without findings
            return self._decision(
                experience.id,
                LearningAction.SKIP,
                reasons=("Diagnosis contains no actionable findings.",),
            )

        retrieval = self.procedure_retriever.retrieve(
            self._build_query(experience, outcome, diagnosis)
        )

        reusable = tuple(
            item
            for item in retrieval.procedures
            if (
                item.applicability is not None
                and item.applicability.decision == ReuseDecision.REUSE
            )
        )

        if reusable:
            names = tuple(
                dict.fromkeys(item.procedure.name for item in reusable)
            )

            return self._decision(
                experience.id,
                LearningAction.SKIP,
                reasons=(
                    "An existing validated procedure already applies to this task.",
                    f"Existing procedures: {', '.join(names)}.",
                ),
            )

        return self._decision(
            experience.id,
            LearningAction.EXTRACT,
            reasons=(
                f"Diagnosis identified {len(diagnosis.findings)} finding(s).",
                "No existing applicable procedure was retrieved.",
                "The experience may contribute new procedural knowledge.",
            ),
        )

    def _build_query(
        self,
        experience: Experience,
        outcome: Outcome,
        diagnosis: Diagnosis,
    ) -> RetrievalQuery:
        """Build a retrieval query using the task and diagnosis evidence."""

        finding_context = "\n".join(
            f"{finding.code}: {finding.description}"
            for finding in diagnosis.findings
        )

        task_description = "\n".join(
            part
            for part in (
                experience.task,
                diagnosis.summary,
                finding_context,
            )
            if part.strip()
        )

        return RetrievalQuery(
            task_description=task_description,
            agent_id=experience.agent_id,
            task_type=experience.task_type,
            context={
                "outcome": outcome.status.value,
                "finding_codes": tuple(
                    finding.code for finding in diagnosis.findings
                ),
            },
            max_results=self.max_existing_procedures,
        )

    @staticmethod
    def _validate_inputs(
        experience: Experience,
        outcome: Outcome,
        diagnosis: Diagnosis,
    ) -> None:
        if outcome.experience_id != experience.id:
            raise ValueError(
                "outcome must belong to the supplied experience"
            )

        if diagnosis.experience_id != experience.id:
            raise ValueError(
                "diagnosis must belong to the supplied experience"
            )

    @staticmethod
    def _decision(
        experience_id: str,
        action: LearningAction,
        *,
        allow_llm: bool = False,
        reasons: tuple[str, ...],
    ) -> LearningDecision:
        return LearningDecision(
            experience_id=experience_id,
            action=action,
            allow_llm=allow_llm,
            reasons=reasons,
        )
