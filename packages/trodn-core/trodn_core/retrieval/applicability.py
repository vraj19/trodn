
from dataclasses import dataclass
from enum import Enum

from trodn_core.retrieval.models import (
    RetrievalQuery,
    RetrievedProcedure,
    ApplicabilityAssessment,
    ReuseDecision,
)



class ApplicabilityPolicy:
    """Conservatively assess whether a procedure can be reused."""

    def assess(
        self,
        retrieved: RetrievedProcedure,
        query: RetrievalQuery,
    ) -> ApplicabilityAssessment:
        version = retrieved.version

        task_text = self._normalize(
            " ".join(
                (
                    query.task_description,
                    query.task_type or "",
                    *self._context_values(query.context),
                )
            )
        )

        context_text = self._normalize(
            " ".join(self._context_values(query.context))
        )

        reasons: list[str] = []

        if version.constraints:
            reasons.append(
                "Procedure has constraints that require review."
            )

        if version.warnings:
            reasons.append(
                "Procedure has warnings that require review."
            )

        if reasons:
            return ApplicabilityAssessment(
                decision=ReuseDecision.REVIEW,
                reasons=tuple(reasons),
            )

        if not version.applicability:
            return ApplicabilityAssessment(
                decision=ReuseDecision.EXPLORE,
                reasons=("Procedure has no declared applicability.",),
            )

        applicable = any(
            self._matches(item, task_text)
            for item in version.applicability
        )

        if not applicable:
            return ApplicabilityAssessment(
                decision=ReuseDecision.EXPLORE,
                reasons=(
                    "Declared applicability could not be matched to the task.",
                ),
            )

        missing_preconditions = tuple(
            item
            for item in version.preconditions
            if not self._matches(item, context_text)
        )

        if missing_preconditions:
            return ApplicabilityAssessment(
                decision=ReuseDecision.EXPLORE,
                reasons=tuple(
                    f"Precondition not confirmed: {item}"
                    for item in missing_preconditions
                ),
            )

        return ApplicabilityAssessment(
            decision=ReuseDecision.REUSE,
            reasons=("Applicability matches and all preconditions are confirmed.",),
        )

    @staticmethod
    def _context_values(context: dict) -> tuple[str, ...]:
        """Flatten context values into searchable text."""

        values = []

        for value in context.values():
            if isinstance(value, str):
                values.append(value)
            elif isinstance(value, (list, tuple, set)):
                values.extend(
                    item for item in value if isinstance(item, str)
                )

        return tuple(values)

    @staticmethod
    def _normalize(value: str) -> str:
        return " ".join(value.casefold().split())

    @classmethod
    def _matches(cls, phrase: str, text: str) -> bool:
        """Require the complete normalized phrase to appear."""

        normalized_phrase = cls._normalize(phrase)
        return bool(normalized_phrase) and normalized_phrase in text
