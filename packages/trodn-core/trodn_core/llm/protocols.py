
from typing import Protocol

from .models import (
    GenerationRequest,
    GenerationResponse,
    StructuredGenerationRequest,
    StructuredGenerationResponse,
)


class LLMClient(Protocol):
    """Provider-independent asynchronous LLM interface."""

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:
        ...

    async def generate_structured(
        self,
        request: StructuredGenerationRequest,
    ) -> StructuredGenerationResponse:
        ...
