
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from trodn_core.procedures.models import (
    Procedure,
    ProcedureVersion,
)


def _to_json_compatible(value):
    """Convert supported Python values into JSON-compatible values."""

    if isinstance(value, Enum):
        return value.value

    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, dict):
        return {
            str(key): _to_json_compatible(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [_to_json_compatible(item) for item in value]

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    raise TypeError(
        f"Unsupported value for JSON serialization: {type(value).__name__}"
    )


class ReuseDecision(str, Enum):
    REUSE = "reuse"
    EXPLORE = "explore"
    REVIEW = "review"


@dataclass(frozen=True, slots=True)
class ApplicabilityAssessment:
    decision: ReuseDecision
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "reasons", tuple(self.reasons))


@dataclass(frozen=True, slots=True)
class RetrievalQuery:
    """Describes the task for which reusable knowledge is requested."""

    task_description: str
    agent_id: str | None = None
    task_type: str | None = None
    context: dict = field(default_factory=dict)
    max_results: int = 5

    def __post_init__(self) -> None:
        if not self.task_description.strip():
            raise ValueError("task_description must not be empty")
        if self.agent_id is not None and not self.agent_id.strip():
            raise ValueError("agent_id must not be empty")
        if self.task_type is not None and not self.task_type.strip():
            raise ValueError("task_type must not be empty")
        if self.max_results < 1:
            raise ValueError("max_results must be >= 1")

        object.__setattr__(self, "context", dict(self.context))


@dataclass(frozen=True, slots=True)
class RetrievedProcedure:
    """A retrieved procedure with ranking and applicability signals."""

    procedure: Procedure
    version: ProcedureVersion

    rrf_score: float = 0.0
    keyword_rank: int | None = None
    semantic_rank: int | None = None
    applicability: ApplicabilityAssessment | None = None

    retrieved_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def __post_init__(self) -> None:
        if self.version.procedure_id != self.procedure.id:
            raise ValueError(
                "Procedure version does not belong to procedure"
            )

        if not 0.0 <= self.rrf_score <= 1.0:
            raise ValueError("rrf_score must be between 0 and 1")

        for name in ("keyword_rank", "semantic_rank"):
            rank = getattr(self, name)
            if rank is not None and rank < 1:
                raise ValueError(f"{name} must be >= 1")


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Structured, framework-neutral result of procedure retrieval."""

    query: RetrievalQuery
    procedures: tuple[RetrievedProcedure, ...] = ()
    total_candidates: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "procedures", tuple(self.procedures))

        if self.total_candidates < len(self.procedures):
            raise ValueError(
                "total_candidates cannot be smaller than returned procedures"
            )

    @property
    def has_results(self) -> bool:
        return bool(self.procedures)

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation for agent ingestion."""

        return {
            "query": {
                "task_description": self.query.task_description,
                "agent_id": self.query.agent_id,
                "task_type": self.query.task_type,
                "context": _to_json_compatible(self.query.context),
            },
            "total_candidates": self.total_candidates,
            "procedures": [
                {
                    "procedure": {
                        "id": item.procedure.id,
                        "name": item.procedure.name,
                        "description": item.procedure.description,
                        "origin": item.procedure.origin.value,
                    },
                    "version": {
                        "id": item.version.id,
                        "number": item.version.version,
                        "instructions": [
                            {
                                "instruction": step.instruction,
                                "condition": step.condition,
                                "expected_result": step.expected_result,
                            }
                            for step in item.version.steps
                        ],
                        "applicability": list(item.version.applicability),
                        "preconditions": list(item.version.preconditions),
                        "expected_outcomes": list(
                            item.version.expected_outcomes
                        ),
                        "constraints": list(item.version.constraints),
                        "warnings": list(item.version.warnings),
                    },
                    "ranking": {
                        "rrf_score": item.rrf_score,
                        "keyword_rank": item.keyword_rank,
                        "semantic_rank": item.semantic_rank,
                    },
                    "applicability_assessment": (
                        {
                            "decision": item.applicability.decision.value,
                            "reasons": list(item.applicability.reasons),
                        }
                        if item.applicability is not None
                        else None
                    ),
                }
                for item in self.procedures
            ],
        }

    def to_prompt(self) -> str:
        """Render retrieved procedures as prompt-ready agent context."""

        if not self.procedures:
            return "No reusable procedures were retrieved."

        sections = [
            "Retrieved procedural knowledge",
            "The following procedures are suggestions, not execution commands.",
            "The agent developer controls whether and how they are used.",
        ]

        for index, item in enumerate(self.procedures, start=1):
            version = item.version

            sections.extend(
                [
                    "",
                    f"## {index}. {item.procedure.name}",
                    item.procedure.description,
                    f"Version: {version.version}",
                    f"RRF score: {item.rrf_score:.6f}",
                    f"Keyword rank: {item.keyword_rank}",
                    f"Semantic rank: {item.semantic_rank}",
                ]
            )

            if item.applicability is not None:
                sections.append(
                    f"Applicability decision: "
                    f"{item.applicability.decision.value.upper()}"
                )
                sections.extend(
                    f"Assessment: {reason}"
                    for reason in item.applicability.reasons
                )

            for heading, values in (
                ("Applicable to", version.applicability),
                ("Preconditions", version.preconditions),
                ("Expected outcomes", version.expected_outcomes),
                ("Constraints", version.constraints),
                ("Warnings", version.warnings),
            ):
                if values:
                    sections.append(f"{heading}:")
                    sections.extend(f"- {value}" for value in values)

            sections.append("Instructions:")
            for step_number, step in enumerate(version.steps, start=1):
                sections.append(f"{step_number}. {step.instruction}")

                if step.condition:
                    sections.append(f"   Condition: {step.condition}")

                if step.expected_result:
                    sections.append(
                        f"   Expected result: {step.expected_result}"
                    )

        return "\n".join(sections)
