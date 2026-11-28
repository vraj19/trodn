import json
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from trodn_core.diagnosis.generator import DiagnosisGenerator
from trodn_core.diagnosis.models import (
    Diagnosis,
    Finding,
    FindingSource,
    FindingType,
)
from trodn_core.experience.events import ExecutionEvent, EventType
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome


class RuleBasedDiagnosisGenerator(DiagnosisGenerator):
    """Generate deterministic, evidence-backed findings from execution data."""

    evaluator_version = "rules-v1"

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

        findings = self._find_execution_errors(ordered_events)
        findings.extend(self._find_repeated_tool_calls(ordered_events))

        summary = (
            f"Identified {len(findings)} findings."
            if findings
            else "No notable findings."
        )

        return Diagnosis(
            experience_id=experience.id,
            summary=summary,
            findings=tuple(findings),
            evaluator=self.evaluator_version,
        )

    @staticmethod
    def _find_execution_errors(
        events: tuple[ExecutionEvent, ...],
    ) -> list[Finding]:
        findings = []

        for event in events:
            if event.event_type != EventType.ERROR:
                continue

            findings.append(
                Finding(
                    finding_type=FindingType.FAILURE,
                    code="execution_error",
                    description=f"Execution error observed: {event.name}.",
                    source=FindingSource.OBSERVED,
                    evidence_event_ids=(event.id,),
                )
            )

        return findings

    @classmethod
    def _find_repeated_tool_calls(
        cls,
        events: tuple[ExecutionEvent, ...],
    ) -> list[Finding]:
        grouped: dict[
            tuple[str, str],
            list[ExecutionEvent],
        ] = defaultdict(list)

        for event in events:
            if event.event_type != EventType.TOOL_CALL:
                continue

            signature = cls._tool_call_signature(event)
            grouped[signature].append(event)

        findings = []

        for (tool_name, _), call_events in grouped.items():
            if len(call_events) < 2:
                continue

            findings.append(
                Finding(
                    finding_type=FindingType.INEFFICIENCY,
                    code="repeated_tool_call",
                    description=(
                        f"Repeated identical tool call observed: "
                        f"{tool_name} ({len(call_events)} occurrences)."
                    ),
                    source=FindingSource.OBSERVED,
                    evidence_event_ids=tuple(
                        event.id for event in call_events
                    ),
                )
            )

        return findings

    @classmethod
    def _tool_call_signature(
        cls,
        event: ExecutionEvent,
    ) -> tuple[str, str]:
        signature_data = {
            "input": event.input,
            "output": event.output,
        }

        serialized = json.dumps(
            cls._canonicalize(signature_data),
            sort_keys=True,
            separators=(",", ":"),
        )

        return event.name, serialized

    @classmethod
    def _canonicalize(cls, value: Any) -> Any:
        """Create a deterministic JSON-compatible representation."""

        if isinstance(value, Mapping):
            items = []

            for key, item_value in value.items():
                key_type = type(key)
                items.append(
                    (
                        key_type.__module__,
                        key_type.__qualname__,
                        repr(key),
                        cls._canonicalize(item_value),
                    )
                )

            items.sort(key=lambda item: item[:3])
            return {"__mapping__": items}

        if isinstance(value, (list, tuple)):
            return [cls._canonicalize(item) for item in value]

        if isinstance(value, (set, frozenset)):
            canonical_items = [
                cls._canonicalize(item) for item in value
            ]
            return {
                "__set__": sorted(
                    canonical_items,
                    key=lambda item: json.dumps(
                        item,
                        sort_keys=True,
                        separators=(",", ":"),
                        default=repr,
                    ),
                )
            }

        if value is None or isinstance(value, (str, int, float, bool)):
            return value

        return {
            "__type__": (
                f"{type(value).__module__}.{type(value).__qualname__}"
            ),
            "__repr__": repr(value),
        }