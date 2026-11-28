from trodn.client import Trodn
from trodn.config import TrodnConfig
from trodn.errors import TrodnConfigError

from trodn_core.learning.coordinator import LearningCoordinator
from trodn_core.learning.discovery import ExperienceDiscovery
from trodn_core.procedures.matching import HybridProcedureMatcher
from trodn_core.retrieval.hybrid_retriever import HybridProcedureRetriever
from trodn_core.retrieval.indexing import ProcedureEmbeddingIndexer
from trodn_core.retrieval.semantic import SemanticMatcher
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.diagnoses import SQLiteDiagnosisRepository
from trodn_core.storage.sqlite.embeddings import SQLiteEmbeddingRepository
from trodn_core.storage.sqlite.events import SQLiteExecutionEventRepository
from trodn_core.storage.sqlite.experiences import SQLiteExperienceRepository
from trodn_core.storage.sqlite.learning_claims import (
    SQLiteLearningClaimRepository,
)
from trodn_core.storage.sqlite.learning_cycle_experiences import (
    SQLiteLearningCycleExperienceRepository,
)
from trodn_core.storage.sqlite.learning_cycles import (
    SQLiteLearningCycleRepository,
)
from trodn_core.storage.sqlite.outcomes import SQLiteOutcomeRepository
from trodn_core.storage.sqlite.procedures import SQLiteProcedureRepository


def create_local_trodn(config: TrodnConfig) -> Trodn:
    """Create a locally backed Trodn SDK instance."""

    database = SQLiteDatabase(config.database_path)

    try:
        experience_repository = SQLiteExperienceRepository(database)
        event_repository = SQLiteExecutionEventRepository(database)
        outcome_repository = SQLiteOutcomeRepository(database)
        diagnosis_repository = SQLiteDiagnosisRepository(database)
        procedure_repository = SQLiteProcedureRepository(database)

        cycle_repository = SQLiteLearningCycleRepository(database)
        claim_repository = SQLiteLearningClaimRepository(database)
        history_repository = SQLiteLearningCycleExperienceRepository(database)

        semantic_matcher = None
        procedure_retriever = None
        procedure_indexer = None
        procedure_matcher = None

        if config.embedding_provider is not None:
            embedding_repository = SQLiteEmbeddingRepository(database)

            # Shared by retrieval and candidate matching.
            semantic_matcher = SemanticMatcher(
                embedding_provider=config.embedding_provider,
                embedding_repository=embedding_repository,
                procedure_repository=procedure_repository,
            )

            procedure_retriever = HybridProcedureRetriever(
                procedure_repository=procedure_repository,
                semantic_matcher=semantic_matcher,
                event_repository=event_repository,
                outcome_repository=outcome_repository,
                diagnosis_repository=diagnosis_repository,
            )

            procedure_matcher = HybridProcedureMatcher(
                procedure_repository=procedure_repository,
                semantic_matcher=semantic_matcher,
            )

            procedure_indexer = ProcedureEmbeddingIndexer(
                procedure_repository=procedure_repository,
                embedding_repository=embedding_repository,
                embedding_provider=config.embedding_provider,
            )

        learning_coordinator = None

        if config.extractor is not None:
            required_components = {
                "embedding_provider": config.embedding_provider,
                "rule_based_generator": config.rule_based_generator,
                "composite_diagnosis_generator": (
                    config.composite_diagnosis_generator
                ),
                "learning_policy": config.learning_policy,
                "procedure_matcher": procedure_matcher,
                "procedure_indexer": procedure_indexer,
                "semantic_matcher": semantic_matcher,
            }

            missing = [
                name
                for name, value in required_components.items()
                if value is None
            ]

            if missing:
                raise TrodnConfigError(
                    "Cannot initialize learning. Missing: "
                    f"{', '.join(missing)}"
                )

            discovery = ExperienceDiscovery(
                experience_repository=experience_repository,
                claim_repository=claim_repository,
            )

            learning_coordinator = LearningCoordinator(
                discovery=discovery,
                cycle_repository=cycle_repository,
                history_repository=history_repository,
                claim_repository=claim_repository,
                diagnosis_repository=diagnosis_repository,
                procedure_repository=procedure_repository,
                extractor=config.extractor,
                matcher=procedure_matcher,
                event_repository=event_repository,
                outcome_repository=outcome_repository,
                procedure_indexer=procedure_indexer,
                semantic_index=semantic_matcher,
                rule_based_generator=config.rule_based_generator,
                composite_diagnosis_generator=(
                    config.composite_diagnosis_generator
                ),
                learning_policy=config.learning_policy,
                validator=config.validator,
            )

        return Trodn(
            learning_coordinator=learning_coordinator,
            procedure_retriever=procedure_retriever,
            experience_repository=experience_repository,
            event_repository=event_repository,
            outcome_repository=outcome_repository,
            database=database,
        )

    except Exception:
        database.close()
        raise