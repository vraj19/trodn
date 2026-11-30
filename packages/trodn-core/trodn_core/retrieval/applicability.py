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

        context_values = self._context_values(query.context)

        task_text = self._normalize(
            " ".join(
                (
                    query.task_description,
                    query.task_type or "",
                    *context_values,
                )
            )
        )

        # 1. No declared applicability requires further exploration.
        if not version.applicability:
            return ApplicabilityAssessment(
                decision=ReuseDecision.EXPLORE,
                reasons=(
                    "Procedure has no declared applicability.",
                ),
            )

        # 2. Applicability is the first eligibility check.
        applicable = any(
            self._matches(item, task_text)
            for item in version.applicability
        )

        if not applicable:
            return ApplicabilityAssessment(
                decision=ReuseDecision.EXPLORE,
                reasons=(
                    "Declared applicability could not be established through "
                    "text matching. Further assessment is required.",
                ),
            )

        reasons: list[str] = []

        # 3. Declared constraints require review.
        # The current string-based model does not distinguish
        # violated constraints from constraints requiring verification.
        if version.constraints:
            reasons.append(
                "Procedure has declared constraints that require review."
            )

        # Warnings are informational and do not independently
        # prevent procedure reuse.
        if version.warnings:
            reasons.extend(
                f"Procedure warning: {warning}"
                for warning in version.warnings
            )

        # 4. Check preconditions against both task and context.
        unverified_preconditions = tuple(
            item
            for item in version.preconditions
            if not self._matches(item, task_text)
        )

        if unverified_preconditions:
            reasons.extend(
                f"Precondition not verified: {item}"
                for item in unverified_preconditions
            )

            return ApplicabilityAssessment(
                decision=ReuseDecision.EXPLORE,
                reasons=tuple(reasons),
            )

        # 5. Constraints require review even when preconditions
        # are confirmed.
        if version.constraints:
            return ApplicabilityAssessment(
                decision=ReuseDecision.REVIEW,
                reasons=tuple(reasons),
            )

        # 6. Applicability and preconditions passed.
        # Warnings remain visible but do not block reuse.
        return ApplicabilityAssessment(
            decision=ReuseDecision.REUSE,
            reasons=tuple(
                [
                    "Applicability matches and all declared preconditions are mentioned in the task or context.",
                    *reasons,
                ]
            ),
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

        return (
            bool(normalized_phrase)
            and normalized_phrase in text
        )