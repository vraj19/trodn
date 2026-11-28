"""Public exceptions raised by the Trodn SDK."""


class TrodnError(Exception):
    """Base exception for Trodn SDK errors."""


class TrodnConfigError(TrodnError, ValueError):
    """Raised when the SDK configuration is invalid."""


class TrodnNotConfiguredError(TrodnError, RuntimeError):
    """Raised when a requested SDK capability is not configured."""


class TrodnClosedError(TrodnError, RuntimeError):
    """Raised when an operation is attempted on a closed SDK instance."""