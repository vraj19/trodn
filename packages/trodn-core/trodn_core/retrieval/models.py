
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from math import isfinite
from typing import Any

from trodn_core.procedures.models import Procedure, ProcedureVersion

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from trodn_core.retrieval.selection import SelectionAssessment


class ReuseDecision(str, Enum):
    REUSE = "reuse"
    EXPLORE = "explore"
    REVIEW = "review"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True, slots=True)
class ApplicabilityAssessment:
    decision: ReuseDecision
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "reasons", tuple(self.reasons))


@dataclass(frozen=True, slots=True)
class RetrievalQuery:
    task_description: str
    agent_id: str | None = None
    task_type: str | None = None
    context: dict[str, Any] = field(default_factory=dict)
    max_results: int = 5

    def __post_init__(self) -> None:
        if not self.task_description.strip():
            raise ValueError("task_description cannot be empty")

        if self.agent_id is not None and not self.agent_id.strip():
            raise ValueError("agent_id cannot be empty")

        if self.task_type is not None and not self.task_type.strip():
            raise ValueError("task_type cannot be empty")

        if self.max_results < 1:
            raise ValueError("max_results must be >= 1")

        object.__setattr__(self, "context", dict(self.context))


@dataclass(frozen=True, slots=True)
class RetrievedProcedure:
    procedure: Procedure
    version: ProcedureVersion
    rrf_score: float = 0.0
    keyword_rank: int | None = None
    semantic_rank: int | None = None
    semantic_similarity: float | None = None
    applicability: ApplicabilityAssessment | None = None
    selection: SelectionAssessment | None = None
    retrieved_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    
    def __post_init__(self) -> None:
        if self.version.procedure_id != self.procedure.id:
            raise ValueError(
                "Procedure version does not belong to procedure"
            )

        if not isfinite(self.rrf_score) or not 0.0 <= self.rrf_score <= 1.0:
            raise ValueError("rrf_score must be finite and between 0 and 1")

        if self.semantic_similarity is not None:
            if not isfinite(self.semantic_similarity):
                raise ValueError("semantic_similarity must be finite")

        if self.keyword_rank is not None and self.keyword_rank < 1:
            raise ValueError("keyword_rank must be >= 1")

        if self.semantic_rank is not None and self.semantic_rank < 1:
            raise ValueError("semantic_rank must be >= 1")

        if (
            self.retrieved_at.tzinfo is None
            or self.retrieved_at.utcoffset() is None
        ):
            raise ValueError("retrieved_at must be timezone-aware")


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    query: RetrievalQuery
    procedures: tuple[RetrievedProcedure, ...] = ()
    total_candidates: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "procedures", tuple(self.procedures))

        if self.total_candidates < len(self.procedures):
            raise ValueError(
                "total_candidates cannot be less than returned procedures"
            )

    @property
    def has_results(self) -> bool:
        return bool(self.procedures)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": {
                "task_description": self.query.task_description,
                "agent_id": self.query.agent_id,
                "task_type": self.query.task_type,
                "context": self.query.context,
                "max_results": self.query.max_results,
            },
            "total_candidates": self.total_candidates,
            "procedures": [
                {
                    "procedure_id": item.procedure.id,
                    "procedure_name": item.procedure.name,
                    "version_id": item.version.id,
                    "version": item.version.version,
                    "rrf_score": item.rrf_score,
                    "keyword_rank": item.keyword_rank,
                    "semantic_rank": item.semantic_rank,
                    "semantic_similarity": item.semantic_similarity,
                    "applicability": (
                        {
                            "decision": item.applicability.decision.value,
                            "reasons": item.applicability.reasons,
                        }
                        if item.applicability is not None
                        else None
                    ),
                    "steps": [
                        {
                            "instruction": step.instruction,
                            "condition": step.condition,
                            "expected_result": step.expected_result,
                        }
                        for step in item.version.steps
                    ],
                    "selection": (
                        {
                            "score": item.selection.score,
                            "relevance_score": item.selection.relevance_score,
                            "reliability_score": item.selection.reliability_score,
                            "applicability_score": item.selection.applicability_score,
                            "validation_status": item.selection.validation_status.value,
                            "suggested_decision": item.selection.suggested_decision.value,
                            "tier": item.selection.tier.value,
                            "reliability_mean": item.selection.reliability_mean,
                            "reliability_lower_bound": (
                                item.selection.reliability_lower_bound
                            ),
                            "reliability_runs": item.selection.reliability_runs,
                            "reasons": item.selection.reasons,
                        }
                        if item.selection is not None
                        else None
                    ),
                    "retrieved_at": item.retrieved_at.isoformat(),
                }
                for item in self.procedures
            ],
            
        }

    def to_prompt(self) -> str:
        if not self.procedures:
            return "No relevant procedures were found."

        sections = [
            "The following retrieved procedures may help with the task.",
            "Treat them as guidance, not unconditional commands.",
        ]

        for index, item in enumerate(self.procedures, start=1):
            procedure = item.procedure
            version = item.version

            sections.append(
                f"\n## Procedure {index}: {procedure.name}"
                f"\nVersion: {version.version}"
                f"\nDescription: {procedure.description}"
                f"\nRetrieval score: {item.rrf_score:.4f}"
            )

            if item.applicability is not None:
                sections.append(
                    f"Applicability: {item.applicability.decision.value}"
                )
                sections.extend(
                    f"- {reason}"
                    for reason in item.applicability.reasons
                )

            if item.selection is not None:
                selection = item.selection

                usage_guidance = {
                    "use": "Suitable for reuse, subject to the agent's task context.",
                    "suggest": "Consider this procedure, but review before applying.",
                    "ignore": "Do not use this procedure for the current task.",
                }[selection.tier.value]

                sections.append(
                    f"\nSelection tier: {selection.tier.value.upper()}"
                    f"\nSuggested decision: {selection.suggested_decision.value}"
                    f"\nValidation status: {selection.validation_status.value}"
                    f"\nUsage guidance: {usage_guidance}"
                    f"\nSelection score: {selection.score:.4f}"
                    f"\nReliability mean: {selection.reliability_mean:.3f}"
                    f"\nReliability lower bound: "
                    f"{selection.reliability_lower_bound:.3f}"
                    f"\nAttributed runs: {selection.reliability_runs}"
                )

                sections.extend(
                    f"- {reason}"
                    for reason in selection.reasons
                )

            sections.append("\nSteps:")

            for step_index, step in enumerate(version.steps, start=1):
                sections.append(f"{step_index}. {step.instruction}")

                if step.condition:
                    sections.append(f"   Condition: {step.condition}")

                if step.expected_result:
                    sections.append(
                        f"   Expected result: {step.expected_result}"
                    )

        return "\n".join(sections)
