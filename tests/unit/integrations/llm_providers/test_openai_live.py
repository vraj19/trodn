
import os

import pytest

from trodn_core.llm.models import (
    GenerationMessage,
    GenerationRequest,
    MessageRole,
    StructuredGenerationRequest,
)
from trodn_integrations.llm_providers.openai import OpenAIClient
from dotenv import load_dotenv

load_dotenv()

pytestmark = pytest.mark.live


import pytest_asyncio


@pytest_asyncio.fixture
async def openai_adapter():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY is not set")

    adapter = OpenAIClient(api_key=api_key)

    try:
        yield adapter
    finally:
        await adapter.close()


@pytest.mark.asyncio
async def test_openai_real_text_generation(openai_adapter):
    model = os.getenv("TRODN_OPENAI_MODEL", "gpt-4o-mini")

    request = GenerationRequest(
        messages=(
            GenerationMessage(
                role=MessageRole.USER,
                content="Reply with exactly: Trodn live test passed",
            ),
        ),
        model=model,
        max_output_tokens=50,
    )

    response = await openai_adapter.generate(request)

    assert response.content.strip() == "Trodn live test passed"
    assert response.model
    assert response.provider.lower() == "openai"
    assert response.usage.total_tokens > 0


@pytest.mark.asyncio
async def test_openai_real_structured_generation(openai_adapter):
    model = os.getenv("TRODN_OPENAI_MODEL", "gpt-4o-mini")

    request = StructuredGenerationRequest(
        messages=(
            GenerationMessage(
                role=MessageRole.USER,
                content="Return a JSON object with status set to 'passed'.",
            ),
        ),
        model=model,
        schema_name="live_test_result",
        json_schema={
            "type": "object",
            "properties": {
                "status": {"type": "string"},
            },
            "required": ["status"],
            "additionalProperties": False,
        },
        max_output_tokens=100,
    )

    response = await openai_adapter.generate_structured(request)

    assert response.data["status"] == "passed"
    assert response.model
    assert response.provider.lower() == "openai"
    assert response.usage.total_tokens > 0
