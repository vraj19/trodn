
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True, slots=True)
class GenerationMessage:
    role: MessageRole
    content: str


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    messages: tuple[GenerationMessage, ...]
    model: str
    max_output_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class GenerationResponse:
    content: str
    model: str
    provider: str
    finish_reason: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass(frozen=True, slots=True)
class StructuredGenerationRequest:
    messages: tuple[GenerationMessage, ...]
    model: str
    json_schema: dict[str, Any]
    schema_name: str = "response"
    max_output_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class StructuredGenerationResponse:
    data: dict[str, Any]
    model: str
    provider: str
    finish_reason: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
