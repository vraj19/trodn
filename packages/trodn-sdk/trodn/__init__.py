"""Public Python SDK for Trodn agent learning infrastructure."""

from .client import Trodn
from .config import TrodnConfig
from .errors import (
    TrodnClosedError,
    TrodnConfigError,
    TrodnError,
    TrodnNotConfiguredError,
)
from .factory import create_local_trodn
from trodn_core.experience.outcomes import OutcomeStatus
from trodn_core.learning.models import LearningCycle
from trodn_core.experience.events import EventType

__version__ = "0.1.0"

__all__ = [
    "Trodn",
    "TrodnConfig",
    "TrodnError",
    "TrodnConfigError",
    "TrodnNotConfiguredError",
    "TrodnClosedError",
    "create_local_trodn",
    "OutcomeStatus",
    "LearningCycle",
    "EventType",
    "__version__",
]