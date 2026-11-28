
import json
from math import isfinite
from typing import Any

from trodn_core.diagnosis.generator import DiagnosisGenerator
from trodn_core.diagnosis.models import (
    Diagnosis,
    Finding,
    FindingSource,
    FindingType,
)
from trodn_core.experience.events import ExecutionEvent
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome
from trodn_core.llm import (
    GenerationMessage,
    LLMClient,
    MessageRole,
    StructuredGenerationRequest,
)


DIAGNOSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
        },
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "finding_type": {
                        "type": "string",
                        "enum": [
                            "failure",
                            "inefficiency",
                            "risk",
                        ],
                    },
                    "code": {
                        "type": "string",
                    },
                    "description": {
                        "type": "string",
                    },
                    "evidence_event_ids": {
                        "type": "array",
                        "items": {
                            "type": "string",
                        },
                    },
                    "confidence": {
                        "type": "number",
                    },
                },
                "required": [
                    "finding_type",
                    "code",
                    "description",
                    "evidence_event_ids",
                    "confidence",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "summary",
        "findings",
    ],
    "additionalProperties": False,
}


SYSTEM_PROMPT = """
You are an execution diagnosis component for an AI agent learning system.

Analyze the supplied agent experience, execution events, and outcome.

Identify:
- Likely causes of execution failures.
- Inefficiencies and unnecessary actions.
- Risks in the execution approach.
- Reusable observations that could improve future executions.

Rules:
1. Do not restate the outcome as a finding.
2. Do not invent events, evidence, or event IDs.
3. Every finding must reference one or more supplied event IDs.
4. Distinguish observed facts from inferred explanations.
   All findings you produce here are inferred findings.
5. Do not claim a root cause unless the execution evidence supports it.
6. Avoid generic recommendations unrelated to the observed execution.
7. Use stable machine-readable finding codes in snake_case.
8. Only produce failure, inefficiency, or risk findings.
9. If there are no meaningful findings, return an empty findings array.
10. Confidence must be between 0.0 and 1.0.
"""


class LLMBasedDiagnosisGenerator(DiagnosisGenerator):
    """Generate inferred execution findings using an LLM."""

    def __init__(
        self,
        client: LLMClient,
        model: str,
        max_output_tokens: int = 2048,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty")

        if (
            isinstance(max_output_tokens, bool)
            or max_output_tokens < 1
        ):
            raise ValueError("max_output_tokens must be at least 1")

        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens

    async def generate(
        self,
        experience: Experience,
        events: tuple[ExecutionEvent, ...],
        outcome: Outcome,
    ) -> Diagnosis:
        if outcome.experience_id != experience.id:
            raise ValueError(
                "outcome must belong to the supplied experience"
            )

        if any(event.experience_id != experience.id for event in events):
            raise ValueError(
                "all events must belong to the supplied experience"
            )

        ordered_events = tuple(
            sorted(events, key=lambda event: event.sequence_number)
        )

        request = StructuredGenerationRequest(
            messages=(
                GenerationMessage(
                    role=MessageRole.SYSTEM,
                    content=SYSTEM_PROMPT,
                ),
                GenerationMessage(
                    role=MessageRole.USER,
                    content=self._build_execution_context(
                        experience,
                        ordered_events,
                        outcome,
                    ),
                ),
            ),
            model=self.model,
            max_output_tokens=self.max_output_tokens,
            schema_name="execution_diagnosis",
            json_schema=DIAGNOSIS_SCHEMA,
        )

        response = await self.client.generate_structured(request)

        findings = self._build_findings(
            response.data,
            ordered_events,
        )

        summary = response.data.get("summary")

        if not isinstance(summary, str):
            raise ValueError("Diagnosis summary must be a string")

        return Diagnosis(
            experience_id=experience.id,
            summary=summary,
            findings=tuple(findings),
            evaluator=f"{response.provider}:{response.model}",
            metadata={
                "provider": response.provider,
                "model": response.model,
                "usage": {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
            },
        )

    @staticmethod
    def _build_execution_context(
        experience: Experience,
        events: tuple[ExecutionEvent, ...],
        outcome: Outcome,
    ) -> str:
        context = {
            "experience": {
                "id": experience.id,
                "agent_id": experience.agent_id,
                "task": experience.task,
                "task_type": experience.task_type,
                "metadata": experience.metadata,
            },
            "outcome": {
                "status": outcome.status.value,
                "summary": outcome.summary,
            },
            "events": [
                {
                    "id": event.id,
                    "sequence_number": event.sequence_number,
                    "agent_id": event.agent_id,
                    "event_type": event.event_type.value,
                    "name": event.name,
                    "input": dict(event.input),
                    "output": dict(event.output),
                    "metadata": dict(event.metadata),
                }
                for event in events
            ],
        }

        return json.dumps(context, default=str, ensure_ascii=False)

    @staticmethod
    def _build_findings(
        data: dict[str, Any],
        events: tuple[ExecutionEvent, ...],
    ) -> list[Finding]:
        if not isinstance(data, dict):
            raise ValueError("Structured diagnosis must be an object")

        raw_findings = data.get("findings")

        if not isinstance(raw_findings, list):
            raise ValueError("Diagnosis findings must be a list")

        valid_event_ids = {event.id for event in events}
        findings = []

        allowed_types = {
            FindingType.FAILURE,
            FindingType.INEFFICIENCY,
            FindingType.RISK,
        }

        for item in raw_findings:
            if not isinstance(item, dict):
                raise ValueError("Each finding must be an object")

            try:
                finding_type = FindingType(item["finding_type"])
                code = item["code"]
                description = item["description"]
                evidence_event_ids = item["evidence_event_ids"]
                confidence = item["confidence"]

            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(
                    "LLM returned an invalid finding"
                ) from exc
            
            if finding_type not in allowed_types:
                raise ValueError(
                    f"Unsupported LLM finding type: {finding_type.value}"
                )

            if not isinstance(code, str) or not code.strip():
                raise ValueError("Finding code must not be empty")

            if (
                not isinstance(description, str)
                or not description.strip()
            ):
                raise ValueError("Finding description must not be empty")

            if not isinstance(evidence_event_ids, list) or not evidence_event_ids:
                raise ValueError(
                    "Every finding must reference at least one event"
                )

            if any(
                not isinstance(event_id, str)
                or event_id not in valid_event_ids
                for event_id in evidence_event_ids
            ):
                raise ValueError(
                    "Finding references an unknown evidence event"
                )

            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not isfinite(confidence)
                or not 0.0 <= confidence <= 1.0
            ):
                raise ValueError(
                    "Finding confidence must be between 0 and 1"
                )

            findings.append(
                Finding(
                    finding_type=finding_type,
                    code=code,
                    description=description,
                    source=FindingSource.INFERRED,
                    evidence_event_ids=tuple(evidence_event_ids),
                    confidence=float(confidence),
                )
            )

        return findings
