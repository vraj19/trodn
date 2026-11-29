from dataclasses import dataclass
from pathlib import Path

from trodn.errors import TrodnConfigError
from trodn_core.diagnosis.generator import DiagnosisGenerator
from trodn_core.learning.policy import LearningPolicy
from trodn_core.procedures.extraction import ProcedureExtractor
from trodn_core.procedures.validation import ProcedureValidator
from trodn_core.retrieval.applicability import ApplicabilityPolicy
from trodn_core.retrieval.embeddings import EmbeddingProvider
from trodn_core.retrieval.selection import SelectionPolicy
from trodn_core.llm.protocols import LLMClient


@dataclass(frozen=True, slots=True)
class TrodnConfig:
    """Configuration for a local Trodn instance."""

    database_path: str | Path = "trodn.db"

    # Required for learning features
    embedding_provider: EmbeddingProvider | None = None
    llm_client: LLMClient | None = None

    # Optional - will use concrete defaults if not provided
    extractor: ProcedureExtractor | None = None
    rule_based_generator: DiagnosisGenerator | None = None
    llm_based_generator: DiagnosisGenerator | None = None
    learning_policy: LearningPolicy | None = None
    validator: ProcedureValidator | None = None
    applicability_policy: ApplicabilityPolicy | None = None
    selection_policy: SelectionPolicy | None = None

    def __post_init__(self) -> None:
        if not str(self.database_path).strip():
            raise TrodnConfigError(
                "database_path must not be empty"
            )

        learning_components = {
            "extractor": self.extractor,
            "rule_based_generator": self.rule_based_generator,
            "llm_based_generator": self.llm_based_generator,
            "learning_policy": self.learning_policy,
            "validator": self.validator,
        }

        learning_configured = any(
            component is not None
            for component in learning_components.values()
        )

        # If user explicitly configures any learning component,
        # they must provide embedding_provider and llm_client
        if learning_configured:
            if self.embedding_provider is None:
                raise TrodnConfigError(
                    "embedding_provider is required when learning is configured"
                )

            if self.llm_client is None:
                raise TrodnConfigError(
                    "llm_client is required when learning is configured"
                )