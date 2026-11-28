
from trodn_core.diagnosis.generator import DiagnosisGenerator
from trodn_core.diagnosis.models import (
    Diagnosis,
    Finding,
    FindingSource,
)
from trodn_core.experience.events import ExecutionEvent
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome


class CompositeDiagnosisGenerator(DiagnosisGenerator):
    """Combine rule-based and LLM-assisted diagnosis findings."""

    evaluator_version = "composite-v1"

    def __init__(
        self,
        rule_based_generator: DiagnosisGenerator,
        llm_based_generator: DiagnosisGenerator,
    ) -> None:
        self.rule_based_generator = rule_based_generator
        self.llm_based_generator = llm_based_generator

    async def generate(
        self,
        experience: Experience,
        events: tuple[ExecutionEvent, ...],
        outcome: Outcome,
    ) -> Diagnosis:
        rule_diagnosis = await self.rule_based_generator.generate(
            experience=experience,
            events=events,
            outcome=outcome,
        )

        llm_diagnosis = await self.llm_based_generator.generate(
            experience=experience,
            events=events,
            outcome=outcome,
        )

        if rule_diagnosis.experience_id != experience.id:
            raise ValueError(
                "rule-based diagnosis belongs to a different experience"
            )

        if llm_diagnosis.experience_id != experience.id:
            raise ValueError(
                "LLM-based diagnosis belongs to a different experience"
            )

        findings = self._merge_findings(
            rule_diagnosis.findings,
            llm_diagnosis.findings,
        )

        summaries = tuple(
            dict.fromkeys(
                summary.strip()
                for summary in (
                    rule_diagnosis.summary,
                    llm_diagnosis.summary,
                )
                if summary and summary.strip()
            )
        )

        return Diagnosis(
            experience_id=experience.id,
            summary=" ".join(summaries),
            findings=findings,
            evaluator=self.evaluator_version,
            metadata={
                "components": {
                    "rule_based": rule_diagnosis.evaluator,
                    "llm_based": llm_diagnosis.evaluator,
                },
                "llm_metadata": dict(llm_diagnosis.metadata),
            },
        )

    @staticmethod
    def _merge_findings(
        observed_findings: tuple[Finding, ...],
        inferred_findings: tuple[Finding, ...],
    ) -> tuple[Finding, ...]:
        """Merge findings, preferring observed findings over duplicates."""

        merged: list[Finding] = []
        seen: set[tuple[str, frozenset[str]]] = set()

        for finding in observed_findings:
            if finding.source != FindingSource.OBSERVED:
                raise ValueError(
                    "Rule-based generator must produce observed findings"
                )

            key = (
                finding.code,
                frozenset(finding.evidence_event_ids),
            )

            if key not in seen:
                seen.add(key)
                merged.append(finding)

        for finding in inferred_findings:
            if finding.source != FindingSource.INFERRED:
                raise ValueError(
                    "LLM-based generator must produce inferred findings"
                )

            key = (
                finding.code,
                frozenset(finding.evidence_event_ids),
            )

            if key not in seen:
                seen.add(key)
                merged.append(finding)

        return tuple(merged)
