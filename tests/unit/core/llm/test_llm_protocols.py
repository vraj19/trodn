
import pytest

from trodn_core.llm import (
    GenerationRequest,
    GenerationResponse,
    LLMClient,
    StructuredGenerationRequest,
    StructuredGenerationResponse,
)

pytestmark = pytest.mark.llm

class FakeLLMClient:
    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:
        return GenerationResponse(
            content="Generated text",
            model=request.model,
            provider="fake",
        )

    async def generate_structured(
        self,
        request: StructuredGenerationRequest,
    ) -> StructuredGenerationResponse:
        return StructuredGenerationResponse(
            data={"result": "success"},
            model=request.model,
            provider="fake",
        )


@pytest.mark.asyncio
async def test_llm_client_protocol():
    client: LLMClient = FakeLLMClient()

    response = await client.generate(
        GenerationRequest(
            messages=(),
            model="test-model",
        )
    )

    assert response.content == "Generated text"


@pytest.mark.asyncio
async def test_llm_client_structured_generation():
    client: LLMClient = FakeLLMClient()

    response = await client.generate_structured(
        StructuredGenerationRequest(
            messages=(),
            model="test-model",
            json_schema={"type": "object"},
        )
    )

    assert response.data == {"result": "success"}
