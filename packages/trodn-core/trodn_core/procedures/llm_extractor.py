
from typing import Any

from trodn_core.diagnosis.models import Finding
from trodn_core.experience.events import ExecutionEvent
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome
from trodn_core.llm.models import (
    GenerationMessage,
    MessageRole,
    StructuredGenerationRequest,
)
from trodn_core.llm.protocols import LLMClient

from trodn_core.procedures.models import (
    Procedure,
    ProcedureStep,
    ProcedureVersion,
)

from trodn_core.procedures.extraction import (
    ExtractionResult,
    ProcedureExtractor,
)

PROCEDURE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "description": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "instruction": {"type": "string"},
                    "condition": {"type": ["string", "null"]},
                    "expected_result": {"type": ["string", "null"]},
                },
                "required": [
                    "instruction",
                    "condition",
                    "expected_result",
                ],
                "additionalProperties": False,
            },
        },
        "applicability": {
            "type": "array",
            "items": {"type": "string"},
        },
        "preconditions": {
            "type": "array",
            "items": {"type": "string"},
        },
        "expected_outcomes": {
            "type": "array",
            "items": {"type": "string"},
        },
        "constraints": {
            "type": "array",
            "items": {"type": "string"},
        },
        "warnings": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": [
        "name",
        "description",
        "steps",
        "applicability",
        "preconditions",
        "expected_outcomes",
        "constraints",
        "warnings",
    ],
    "additionalProperties": False,
}


class LLMProcedureExtractor(ProcedureExtractor):
    """Extract a reusable procedure from diagnosed findings using an LLM."""

    def __init__(
        self,
        client: LLMClient,
        model: str,
        max_output_tokens: int = 2000,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty")

        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be >= 1")

        self._client = client
        self._model = model
        self._max_output_tokens = max_output_tokens

    async def extract(
        self,
        findings: tuple[Finding, ...],
    ) -> tuple[ExtractionResult, ...]:
        """Extract one draft procedure from the supplied findings."""

        if not findings:
            return ()

        request = StructuredGenerationRequest(
            messages=(
                GenerationMessage(
                    role=MessageRole.SYSTEM,
                    content=(
                        "You extract reusable, evidence-grounded procedures "
                        "from agent execution findings. Produce one coherent "
                        "procedure only when the findings support it. Do not "
                        "invent steps or claim unsupported outcomes. Keep "
                        "instructions actionable and generalizable. Return "
                        "only data matching the supplied JSON schema."
                    ),
                ),
                GenerationMessage(
                    role=MessageRole.USER,
                    content=self._format_findings(findings),
                ),
            ),
            model=self._model,
            schema_name="procedure_candidate",
            json_schema=PROCEDURE_SCHEMA,
            max_output_tokens=self._max_output_tokens,
        )

        response = await self._client.generate_structured(request)
        data = response.data

        procedure = Procedure(
            name=self._required_string(data, "name"),
            description=self._required_string(data, "description"),
        )

        steps_data = data.get("steps")
        if not isinstance(steps_data, list) or not steps_data:
            raise ValueError("LLM response must contain at least one step")

        steps = tuple(
            ProcedureStep(
                instruction=self._required_string(step, "instruction"),
                condition=self._optional_string(step, "condition"),
                expected_result=self._optional_string(
                    step, "expected_result"
                ),
            )
            for step in steps_data
        )

        version = ProcedureVersion(
            procedure_id=procedure.id,
            version=1,
            steps=steps,
            applicability=self._string_tuple(data, "applicability"),
            preconditions=self._string_tuple(data, "preconditions"),
            expected_outcomes=self._string_tuple(data, "expected_outcomes"),
            constraints=self._string_tuple(data, "constraints"),
            warnings=self._string_tuple(data, "warnings"),
            source_finding_ids=tuple(finding.id for finding in findings),
            source_experience_id=None,
        )

        return (ExtractionResult(procedure=procedure, version=version),)

    @staticmethod
    def _format_findings(findings: tuple[Finding, ...]) -> str:
        lines = ["Extract a reusable procedure from these findings:", ""]

        for finding in findings:
            lines.extend(
                [
                    f"Finding ID: {finding.id}",
                    f"Type: {finding.finding_type.value}",
                    f"Source: {finding.source.value}",
                    f"Confidence: {finding.confidence}",
                    f"Description: {finding.description}",
                    f"Evidence event IDs: {', '.join(finding.evidence_event_ids)}",
                    "",
                ]
            )

        return "\n".join(lines)

    @staticmethod
    def _required_string(data: Any, field: str) -> str:
        if not isinstance(data, dict):
            raise ValueError("LLM response must be a JSON object")

        value = data.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"LLM response field '{field}' must be non-empty")

        return value.strip()

    @staticmethod
    def _optional_string(data: Any, field: str) -> str | None:
        value = data.get(field)
        if value is None:
            return None

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"LLM response field '{field}' must be a non-empty string or null"
            )

        return value.strip()

    @staticmethod
    def _string_tuple(data: dict[str, Any], field: str) -> tuple[str, ...]:
        values = data.get(field, [])

        if not isinstance(values, list):
            raise ValueError(f"LLM response field '{field}' must be a list")

        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError(
                f"LLM response field '{field}' must contain non-empty strings"
            )

        return tuple(value.strip() for value in values)

    async def extract_from_experience(
        self,
        experience: Experience,
        events: tuple[ExecutionEvent, ...],
        outcome: Outcome,
    ) -> tuple[ExtractionResult, ...]:
        """
        Extract reusable procedures from successful execution patterns.

        Analyzes the execution trace (events), their sequence, inputs/outputs,
        and successful outcome to identify generalizable strategies.

        Returns zero or more procedures. Can legitimately return () even from
        successful executions if no meaningful, reusable pattern is identified.
        """

        if not events:
            return ()

        request = StructuredGenerationRequest(
            messages=(
                GenerationMessage(
                    role=MessageRole.SYSTEM,
                    content=(
                        "You extract reusable, evidence-grounded procedures "
                        "from agent execution traces. Analyze the sequence of "
                        "events, decisions, tool calls, and their outcomes "
                        "from a successful execution. Produce one coherent "
                        "procedure only when the execution evidence supports "
                        "it. Do not invent steps or claim unsupported outcomes. "
                        "Keep instructions actionable and generalizable. "
                        "Return only data matching the supplied JSON schema."
                    ),
                ),
                GenerationMessage(
                    role=MessageRole.USER,
                    content=self._format_execution(experience, events, outcome),
                ),
            ),
            model=self._model,
            schema_name="procedure_candidate",
            json_schema=PROCEDURE_SCHEMA,
            max_output_tokens=self._max_output_tokens,
        )

        response = await self._client.generate_structured(request)
        data = response.data

        procedure = Procedure(
            name=self._required_string(data, "name"),
            description=self._required_string(data, "description"),
        )

        steps_data = data.get("steps")
        if not isinstance(steps_data, list) or not steps_data:
            raise ValueError("LLM response must contain at least one step")

        steps = tuple(
            ProcedureStep(
                instruction=self._required_string(step, "instruction"),
                condition=self._optional_string(step, "condition"),
                expected_result=self._optional_string(
                    step, "expected_result"
                ),
            )
            for step in steps_data
        )

        version = ProcedureVersion(
            procedure_id=procedure.id,
            version=1,
            steps=steps,
            applicability=self._string_tuple(data, "applicability"),
            preconditions=self._string_tuple(data, "preconditions"),
            expected_outcomes=self._string_tuple(data, "expected_outcomes"),
            constraints=self._string_tuple(data, "constraints"),
            warnings=self._string_tuple(data, "warnings"),
            source_finding_ids=(),  # Success-based extraction has no findings
            source_experience_id=experience.id,
        )

        return (ExtractionResult(procedure=procedure, version=version),)

    @staticmethod
    def _format_execution(
        experience: Experience,
        events: tuple[ExecutionEvent, ...],
        outcome: Outcome,
    ) -> str:
        lines = [
            "Extract a reusable procedure from this successful execution:",
            "",
            f"Task: {experience.task}",
            f"Agent: {experience.agent_id}",
            f"Outcome: {outcome.status.value}",
            "",
            "Execution trace:",
            "",
        ]

        for event in events:
            lines.extend(
                [
                    f"Event #{event.sequence_number}: {event.name}",
                    f"Type: {event.event_type.value}",
                    f"Input: {event.input}",
                    f"Output: {event.output}",
                    f"Metadata: {event.metadata}",
                    "",
                ]
            )

        if outcome.summary:
            lines.extend(
                [
                    "Summary:",
                    outcome.summary,
                    "",
                ]
            )

        lines.append(
            "Based on this execution, extract generalizable steps that could be "
            "reused in similar tasks."
        )

        return "\n".join(lines)
