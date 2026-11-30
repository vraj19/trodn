__all__ = [
    "OpenAIClient",
    "AnthropicClient",
]

def __getattr__(name: str):
    if name == "OpenAIClient":
        from .openai import OpenAIClient
        return OpenAIClient

    if name == "AnthropicClient":
        from .anthropic import AnthropicClient
        return AnthropicClient

    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}"
    )