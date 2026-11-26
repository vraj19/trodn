
import pytest

from trodn_core.llm import (
    GenerationMessage,
    GenerationRequest,
    GenerationResponse,
    MessageRole,
    StructuredGenerationRequest,
    StructuredGenerationResponse,
    TokenUsage,
)

pytestmark = pytest.mark.llm

def test_generation_request():
    request = GenerationRequest(
        messages=(
            GenerationMessage(
                role=MessageRole.USER,
                content="Hello",
            ),
        ),
        model="test-model",
        max_output_tokens=100,
    )

    assert request.model == "test-model"
    assert request.messages[0].content == "Hello"


def test_generation_response():
    response = GenerationResponse(
        content="Hello!",
        model="test-model",
        provider="test",
        usage=TokenUsage(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
        ),
    )

    assert response.content == "Hello!"
    assert response.usage.total_tokens == 15


def test_structured_generation_request():
    request = StructuredGenerationRequest(
        messages=(
            GenerationMessage(
                role=MessageRole.USER,
                content="Return a person object",
            ),
        ),
        model="test-model",
        json_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string"},
            },
        },
    )

    assert request.schema_name == "response"
    assert request.json_schema["type"] == "object"


def test_structured_generation_response():
    response = StructuredGenerationResponse(
        data={"name": "Viraj"},
        model="test-model",
        provider="test",
    )

    assert response.data["name"] == "Viraj"
