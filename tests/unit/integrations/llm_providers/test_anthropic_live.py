
import os

import pytest

from trodn_core.llm.models import (
    GenerationMessage,
    GenerationRequest,
    MessageRole,
    StructuredGenerationRequest,
)
from trodn_integrations.llm_providers.anthropic import AnthropicClient
from dotenv import load_dotenv

load_dotenv()

pytestmark = pytest.mark.live



import pytest_asyncio


@pytest_asyncio.fixture
async def anthropic_adapter():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        pytest.skip("ANTHROPIC_API_KEY is not set")

    adapter = AnthropicClient(api_key=api_key)

    try:
        yield adapter
    finally:
        await adapter.close()



@pytest.mark.asyncio
async def test_anthropic_real_text_generation(anthropic_adapter):
    model = os.getenv(
        "TRODN_ANTHROPIC_MODEL",
        "claude-3-5-haiku-latest",
    )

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

    response = await anthropic_adapter.generate(request)

    assert response.content.strip() == "Trodn live test passed"
    assert response.model
    assert response.provider.lower() == "anthropic"
    assert response.usage.total_tokens > 0


@pytest.mark.asyncio
async def test_anthropic_real_structured_generation(anthropic_adapter):
    model = os.getenv(
        "TRODN_ANTHROPIC_MODEL",
        "claude-3-5-haiku-latest",
    )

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

    response = await anthropic_adapter.generate_structured(request)

    assert response.data["status"] == "passed"
    assert response.model
    assert response.provider.lower() == "anthropic"
    assert response.usage.total_tokens > 0
