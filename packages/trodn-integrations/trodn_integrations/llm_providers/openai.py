
import json

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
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


class OpenAIClient:
    """Async OpenAI adapter implementing the core LLMClient Protocol."""

    PROVIDER = "openai"

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._client = client or AsyncOpenAI(
            api_key=api_key,
            timeout=timeout,
        )

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:
        try:
            response = await self._client.chat.completions.create(
                model=request.model,
                messages=[
                    {
                        "role": message.role.value,
                        "content": message.content,
                    }
                    for message in request.messages
                ],
                max_completion_tokens=request.max_output_tokens,
            )

            if not response.choices:
                raise LLMProviderError("OpenAI returned no completion choices.")

            choice = response.choices[0]

            if choice.finish_reason != "stop":
                raise LLMProviderError(
                    f"OpenAI structured generation did not complete: "
                    f"{choice.finish_reason}"
                )

            if getattr(choice.message, "refusal", None):
                raise LLMProviderError(
                    "OpenAI refused the structured generation request."
                )
            usage = response.usage

            return GenerationResponse(
                content=choice.message.content or "",
                model=response.model,
                provider=self.PROVIDER,
                finish_reason=choice.finish_reason,
                usage=TokenUsage(
                    input_tokens=usage.prompt_tokens if usage else 0,
                    output_tokens=usage.completion_tokens if usage else 0,
                    total_tokens=usage.total_tokens if usage else 0,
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
            response = await self._client.chat.completions.create(
                model=request.model,
                messages=[
                    {
                        "role": message.role.value,
                        "content": message.content,
                    }
                    for message in request.messages
                ],
                max_completion_tokens=request.max_output_tokens,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": request.schema_name,
                        "strict": True,
                        "schema": request.json_schema,
                    },
                },
            )

            if not response.choices:
                raise LLMProviderError("OpenAI returned no completion choices.")

            choice = response.choices[0]
            if getattr(choice.message, "refusal", None):
                raise LLMProviderError(
                    "OpenAI refused the structured generation request."
                )

            if choice.finish_reason != "stop":
                raise LLMProviderError(
                    f"OpenAI structured generation did not complete: "
                    f"{choice.finish_reason}"
                )
            
            content = choice.message.content

            if not content:
                raise LLMProviderError(
                    "OpenAI returned an empty structured response."
                )

            try:
                data = json.loads(content)
            except json.JSONDecodeError as exc:
                raise LLMProviderError(
                    "OpenAI returned invalid JSON."
                ) from exc

            if not isinstance(data, dict):
                raise LLMProviderError(
                    "Expected a JSON object from structured generation."
                )

            usage = response.usage

            return StructuredGenerationResponse(
                data=data,
                model=response.model,
                provider=self.PROVIDER,
                finish_reason=choice.finish_reason,
                usage=TokenUsage(
                    input_tokens=usage.prompt_tokens if usage else 0,
                    output_tokens=usage.completion_tokens if usage else 0,
                    total_tokens=usage.total_tokens if usage else 0,
                ),
            )

        except (LLMProviderError, LLMAuthenticationError,
                LLMRateLimitError, LLMTimeoutError):
            raise
        except Exception as exc:
            raise self._map_error(exc) from exc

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
