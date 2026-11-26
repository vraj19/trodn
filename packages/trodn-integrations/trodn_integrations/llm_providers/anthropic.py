
from anthropic import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncAnthropic,
    AuthenticationError,
    RateLimitError,
)

from trodn_core.llm import (
    GenerationRequest,
    GenerationResponse,
    LLMAuthenticationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    StructuredGenerationRequest,
    StructuredGenerationResponse,
    TokenUsage,
)


class AnthropicClient:
    """Async Anthropic adapter implementing the core LLMClient Protocol."""

    PROVIDER = "anthropic"

    def __init__(
        self,
        client: AsyncAnthropic | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
        default_max_output_tokens: int = 4096,
    ) -> None:
        self._client = client or AsyncAnthropic(
            api_key=api_key,
            timeout=timeout,
        )
        self._default_max_output_tokens = default_max_output_tokens

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:
        try:
            system, messages = self._prepare_messages(request)

            response = await self._client.messages.create(
                model=request.model,
                system=system,
                messages=messages,
                max_tokens=(
                    request.max_output_tokens
                    or self._default_max_output_tokens
                ),
            )

            content = "".join(
                block.text
                for block in response.content
                if block.type == "text"
            )

            usage = response.usage

            return GenerationResponse(
                content=content,
                model=response.model,
                provider=self.PROVIDER,
                finish_reason=response.stop_reason,
                usage=TokenUsage(
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=(
                        usage.input_tokens + usage.output_tokens
                    ),
                ),
            )

        except (LLMProviderError, LLMAuthenticationError,
                LLMRateLimitError, LLMTimeoutError):
            raise
        except Exception as exc:
            raise self._map_error(exc) from exc

    async def generate_structured(
        self,
        request: StructuredGenerationRequest,
    ) -> StructuredGenerationResponse:
        try:
            system, messages = self._prepare_messages(request)

            response = await self._client.messages.create(
                model=request.model,
                system=system,
                messages=messages,
                max_tokens=(
                    request.max_output_tokens
                    or self._default_max_output_tokens
                ),
                tools=[
                    {
                        "name": request.schema_name,
                        "description": "Return the requested structured response.",
                        "input_schema": request.json_schema,
                    }
                ],
                tool_choice={
                    "type": "tool",
                    "name": request.schema_name,
                },
            )

            tool_blocks = [
                block
                for block in response.content
                if block.type == "tool_use"
                and block.name == request.schema_name
            ]

            if not tool_blocks:
                raise LLMProviderError(
                    "Anthropic did not return the requested structured output."
                )

            data = tool_blocks[0].input

            if not isinstance(data, dict):
                raise LLMProviderError(
                    "Anthropic returned an invalid structured response."
                )

            usage = response.usage

            return StructuredGenerationResponse(
                data=data,
                model=response.model,
                provider=self.PROVIDER,
                finish_reason=response.stop_reason,
                usage=TokenUsage(
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=(
                        usage.input_tokens + usage.output_tokens
                    ),
                ),
            )

        except (LLMProviderError, LLMAuthenticationError,
                LLMRateLimitError, LLMTimeoutError):
            raise
        except Exception as exc:
            raise self._map_error(exc) from exc

    @staticmethod
    def _prepare_messages(request):
        system_messages = [
            message.content
            for message in request.messages
            if message.role.value == "system"
        ]

        messages = [
            {
                "role": message.role.value,
                "content": message.content,
            }
            for message in request.messages
            if message.role.value != "system"
        ]

        return "\n\n".join(system_messages), messages

    @staticmethod
    def _map_error(exc: Exception) -> Exception:
        if isinstance(exc, AuthenticationError):
            return LLMAuthenticationError(str(exc))
        if isinstance(exc, RateLimitError):
            return LLMRateLimitError(str(exc))
        if isinstance(exc, APITimeoutError):
            return LLMTimeoutError(str(exc))
        if isinstance(exc, (APIConnectionError, APIStatusError)):
            return LLMProviderError(str(exc))
        return LLMProviderError(str(exc))

    async def close(self) -> None:
        """Close the underlying SDK client."""
        await self._client.close()
