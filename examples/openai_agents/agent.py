import asyncio
import json
import os
from dataclasses import dataclass, field

from agents import Agent, RunContextWrapper
from agents.decorators import tool

from trodn.experience import ExperienceHandle
from trodn import EventType


class SimulatedPartnerAPI:
    """Simulates a partner API that enforces HTTP 429 retry-after."""

    def __init__(self):
        self.attempts = 0
        self.succeeded = False
        self.attempted_retry = False
        self.retry_available_at: float | None = None

    async def fetch_customer_profile(self, customer_id: str) -> dict:
        self.attempts += 1
        now = asyncio.get_running_loop().time()

        if self.attempts == 1:
            self.retry_available_at = now + 0.1

            return {
                "status_code": 429,
                "error": "rate_limit_exceeded",
                "retry_after_seconds": 0.1,
            }

        self.attempted_retry = True

        if self.retry_available_at is not None and now < self.retry_available_at:
            remaining = self.retry_available_at - now

            return {
                "status_code": 429,
                "error": "rate_limit_exceeded",
                "retry_after_seconds": round(remaining, 3),
            }

        self.succeeded = True

        return {
            "status_code": 200,
            "customer_id": customer_id,
            "name": "Demo Customer",
            "account_status": "active",
        }


@dataclass
class DemoContext:
    experience: ExperienceHandle
    api: SimulatedPartnerAPI
    retrieved_procedures: list = field(default_factory=list)
    applied_procedures: list = field(default_factory=list)

    def mark_procedure_applied(self, delivery):
        """Record that the agent explicitly reported applying a delivery."""
        if delivery not in self.applied_procedures:
            self.applied_procedures.append(delivery)


@tool
async def fetch_customer_profile(
    ctx: RunContextWrapper[DemoContext],
    customer_id: str,
) -> str:
    """Fetch a customer profile from the simulated partner API."""

    api = ctx.context.api
    response = await api.fetch_customer_profile(customer_id)

    ctx.context.experience.record_event(
        "partner_api_request",
        event_type=EventType.ACTION,
        input={
            "customer_id": customer_id,
            "attempt": api.attempts,
        },
        output=response,
        metadata={
            "integration": "openai_agents",
            "service": "partner_api",
        },
    )

    return json.dumps(response)


@tool
async def wait_before_retry(
    ctx: RunContextWrapper[DemoContext],
    seconds: float,
) -> str:
    """Wait before retrying a rate-limited partner API request."""

    delay = max(0.0, min(seconds, 5.0))
    await asyncio.sleep(delay)

    ctx.context.experience.record_event(
        "retry_backoff_wait",
        event_type=EventType.ACTION,
        input={"requested_seconds": seconds},
        output={"waited_seconds": delay},
        metadata={"integration": "openai_agents"},
    )

    return f"Waited {delay:.2f} seconds."


@tool
async def report_procedure_applied(
    ctx: RunContextWrapper[DemoContext],
    procedure_index: int,
) -> str:
    """
    Report application of a specific retrieved procedure.

    Use the one-based procedure number shown in the instructions.
    Call this only when you decide to follow that procedure.
    """

    index = procedure_index - 1
    deliveries = ctx.context.retrieved_procedures

    if index < 0 or index >= len(deliveries):
        return f"No retrieved procedure exists at position {procedure_index}."

    delivery = deliveries[index]
    retrieved = delivery.retrieved_procedure
    procedure = retrieved.procedure if retrieved else None

    if procedure is None:
        return "The selected delivery has no retrieved procedure."

    ctx.context.mark_procedure_applied(delivery)

    return (
        f"Application reported for procedure {procedure.name} "
        f"(version {procedure.version})."
    )


def build_agent(procedure_instructions: str = "") -> Agent[DemoContext]:
    base_instructions = """
You are a customer operations agent.

You can use these tools:
- fetch_customer_profile
- wait_before_retry
- report_procedure_applied

Fetch the requested customer profile.

When the API returns HTTP 429:
1. Read the retry_after_seconds value.
2. If a retrieved procedure applies to this situation, follow it.
3. Before following a retrieved procedure, call report_procedure_applied
   with its one-based procedure number.
4. Call wait_before_retry with the retry_after_seconds value.
5. Retry fetch_customer_profile.

Do not retry indefinitely. If the request still fails after two retries,
explain the error.

Do not claim success unless the API returns HTTP 200.
Explain the final result concisely.
"""

    full_instructions = base_instructions

    if procedure_instructions:
        full_instructions += """

RECOMMENDED PROCEDURES FROM PRIOR LEARNING:

Follow a relevant recommended procedure when handling the task.
Report its application before executing the recommended strategy.
The application report is separate from the final task outcome.

"""
        full_instructions += procedure_instructions

    return Agent(
        name="Customer Operations Agent",
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        instructions=full_instructions,
        tools=[
            fetch_customer_profile,
            wait_before_retry,
            report_procedure_applied,
        ],
    )