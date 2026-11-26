
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from trodn_core.llm import (
    GenerationMessage,
    GenerationRequest,
    MessageRole,
    StructuredGenerationRequest,
)
from trodn_integrations.llm_providers.anthropic import AnthropicClient

pytestmark = pytest.mark.integrations

@pytest.fixture
def sdk_client():
    return SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock()),
        close=AsyncMock(),
    )


@pytest.mark.asyncio
async def test_generate(sdk_client):
    sdk_client.messages.create.return_value = SimpleNamespace(
        model="test-model",
        content=[
            SimpleNamespace(type="text", text="Hello"),
        ],
        stop_reason="end_turn",
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
        ),
    )

    client = AnthropicClient(client=sdk_client)

    response = await client.generate(
        GenerationRequest(
            messages=(
                GenerationMessage(MessageRole.SYSTEM, "Be helpful"),
                GenerationMessage(MessageRole.USER, "Hello"),
            ),
            model="test-model",
        )
    )

    assert response.content == "Hello"
    assert response.provider == "anthropic"
    assert response.usage.total_tokens == 15

    call = sdk_client.messages.create.await_args.kwargs
    assert call["system"] == "Be helpful"
    assert call["messages"][0]["role"] == "user"


@pytest.mark.asyncio
async def test_generate_structured(sdk_client):
    sdk_client.messages.create.return_value = SimpleNamespace(
        model="test-model",
        content=[
            SimpleNamespace(
                type="tool_use",
                name="response",
                input={"name": "Trodn"},
            ),
        ],
        stop_reason="tool_use",
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=8,
        ),
    )

    client = AnthropicClient(client=sdk_client)

    response = await client.generate_structured(
        StructuredGenerationRequest(
            messages=(
                GenerationMessage(MessageRole.USER, "Return a name"),
            ),
            model="test-model",
            json_schema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        )
    )

    assert response.data == {"name": "Trodn"}
    assert response.provider == "anthropic"

    call = sdk_client.messages.create.await_args.kwargs
    assert call["tool_choice"] == {
        "type": "tool",
        "name": "response",
    }


@pytest.mark.asyncio
async def test_close_closes_sdk_client(sdk_client):
    client = AnthropicClient(client=sdk_client)

    await client.close()

    sdk_client.close.assert_awaited_once()
