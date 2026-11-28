from dataclasses import dataclass
from pathlib import Path

from trodn.errors import TrodnConfigError
from trodn_core.diagnosis.generator import DiagnosisGenerator
from trodn_core.learning.policy import LearningPolicy
from trodn_core.procedures.extraction import ProcedureExtractor
from trodn_core.procedures.validation import ProcedureValidator
from trodn_core.retrieval.embeddings import EmbeddingProvider


@dataclass(frozen=True, slots=True)
class TrodnConfig:
    """Configuration for a local Trodn instance."""

    database_path: str | Path = "trodn.db"

    embedding_provider: EmbeddingProvider | None = None

    extractor: ProcedureExtractor | None = None
    rule_based_generator: DiagnosisGenerator | None = None
    composite_diagnosis_generator: DiagnosisGenerator | None = None
    learning_policy: LearningPolicy | None = None
    validator: ProcedureValidator | None = None

    def __post_init__(self) -> None:
        if not str(self.database_path).strip():
            raise TrodnConfigError(
                "database_path must not be empty"
            )

        learning_components = {
            "extractor": self.extractor,
            "rule_based_generator": self.rule_based_generator,
            "composite_diagnosis_generator": (
                self.composite_diagnosis_generator
            ),
            "learning_policy": self.learning_policy,
            "validator": self.validator,
        }

        learning_configured = any(
            component is not None
            for component in learning_components.values()
        )

        if not learning_configured:
            return

        required_components = {
            name: value
            for name, value in learning_components.items()
            if name != "validator"
        }

        missing = [
            name
            for name, value in required_components.items()
            if value is None
        ]

        if missing:
            raise TrodnConfigError(
                "Learning configuration is incomplete. "
                f"Missing: {', '.join(missing)}"
            )

        if self.embedding_provider is None:
            raise TrodnConfigError(
                "embedding_provider is required when learning is enabled"
            )