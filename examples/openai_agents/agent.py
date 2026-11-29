import asyncio
import json
import os
from dataclasses import dataclass

from agents import Agent, RunContextWrapper
from agents.decorators import tool

from trodn.experience import ExperienceHandle
from trodn_core.experience.events import EventType


class SimulatedPartnerAPI:
    """Simulates an external API that initially returns HTTP 429."""

    def __init__(self):
        self.attempts = 0
        self.succeeded = False
        self.attempted_retry = False

    async def fetch_customer_profile(
        self,
        customer_id: str,
    ) -> dict:
        self.attempts += 1

        if self.attempts == 1:
            response = {
                "status_code": 429,
                "error": "rate_limit_exceeded",
                "retry_after_seconds": 0.1,
            }

            await asyncio.sleep(0.1)
            return response

        # Mark that a retry was attempted
        self.attempted_retry = True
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
    retrieved_procedures: list = None

    def __post_init__(self):
        if self.retrieved_procedures is None:
            self.retrieved_procedures = []


@tool
async def fetch_customer_profile(
    ctx: RunContextWrapper[DemoContext],
    customer_id: str,
) -> str:
    """Fetch a customer profile from the partner API."""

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


def build_agent(procedure_instructions: str = "") -> Agent[DemoContext]:
    base_instructions = """
        You are a customer operations agent.

        You can fetch customer profiles using fetch_customer_profile.

        When the API returns HTTP 429:
        1. Recognize that this is a rate-limit response.
        2. Respect the retry_after_seconds value.
        3. Retry the request.
        4. Do not claim success unless the API returns HTTP 200.

        Explain the final result concisely.
        """

    full_instructions = base_instructions + procedure_instructions

    return Agent(
        name="Customer Operations Agent",
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        instructions=full_instructions,
        tools=[fetch_customer_profile],
    )