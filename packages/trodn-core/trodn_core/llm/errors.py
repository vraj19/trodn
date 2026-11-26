
class LLMError(Exception):
    """Base exception for LLM operations."""


class LLMAuthenticationError(LLMError):
    """Provider authentication failed."""


class LLMRateLimitError(LLMError):
    """Provider rate limit was exceeded."""


class LLMTimeoutError(LLMError):
    """Provider request timed out."""


class LLMProviderError(LLMError):
    """Provider returned an unsuccessful response."""
