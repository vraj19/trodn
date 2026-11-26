
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from trodn_core.llm import (
    GenerationMessage,
    GenerationRequest,
    LLMClient,
    LLMProviderError,
    MessageRole,
    StructuredGenerationRequest,
)
from trodn_integrations.llm_providers.openai import OpenAIClient

pytestmark = pytest.mark.integrations

@pytest.fixture
def sdk_client():
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock())
        ),
        close=AsyncMock(),
    )
    return client


@pytest.mark.asyncio
async def test_generate(sdk_client):
    sdk_client.chat.completions.create.return_value = SimpleNamespace(
        model="test-model",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Hello"),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
    )

    client: LLMClient = OpenAIClient(client=sdk_client)

    response = await client.generate(
        GenerationRequest(
            messages=(
                GenerationMessage(MessageRole.USER, "Hello"),
            ),
            model="test-model",
        )
    )

    assert response.content == "Hello"
    assert response.provider == "openai"
    assert response.usage.total_tokens == 15


@pytest.mark.asyncio
async def test_generate_structured(sdk_client):
    sdk_client.chat.completions.create.return_value = SimpleNamespace(
        model="test-model",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='{"name": "Trodn"}'),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=8,
            total_tokens=18,
        ),
    )

    client = OpenAIClient(client=sdk_client)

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
                "additionalProperties": False,
            },
        )
    )

    assert response.data == {"name": "Trodn"}
    assert response.provider == "openai"


@pytest.mark.asyncio
async def test_invalid_structured_json_raises_provider_error(sdk_client):
    sdk_client.chat.completions.create.return_value = SimpleNamespace(
        model="test-model",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="not-json"),
                finish_reason="stop",
            )
        ],
        usage=None,
    )

    client = OpenAIClient(client=sdk_client)

    with pytest.raises(LLMProviderError):
        await client.generate_structured(
            StructuredGenerationRequest(
                messages=(),
                model="test-model",
                json_schema={"type": "object"},
            )
        )


@pytest.mark.asyncio
async def test_close_closes_sdk_client(sdk_client):
    client = OpenAIClient(client=sdk_client)

    await client.close()

    sdk_client.close.assert_awaited_once()
