import logging
import os

from trodn.client import Trodn
from trodn.config import TrodnConfig
from trodn.errors import TrodnConfigError

from trodn_core.diagnosis.rule_based import RuleBasedDiagnosisGenerator
from trodn_core.diagnosis.llm_based import LLMBasedDiagnosisGenerator
from trodn_core.learning.coordinator import LearningCoordinator
from trodn_core.learning.discovery import ExperienceDiscovery
from trodn_core.learning.policy import LearningPolicy
from trodn_core.procedures.llm_extractor import LLMProcedureExtractor
from trodn_core.procedures.matching import HybridProcedureMatcher
from trodn_core.procedures.validation import DefaultProcedureValidator
from trodn_core.retrieval.applicability import ApplicabilityPolicy
from trodn_core.retrieval.hybrid_retriever import HybridProcedureRetriever
from trodn_core.retrieval.indexing import ProcedureEmbeddingIndexer
from trodn_core.retrieval.selection import SelectionPolicy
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

logger = logging.getLogger(__name__)


def _create_default_embedding_provider():
    """Create default embedding provider from environment variables."""
    api_key = os.environ.get("OPENAI_API_KEY")
    
    if api_key:
        from openai import OpenAI
        from trodn_integrations.embeddings import OpenAIEmbeddingProvider
        
        client = OpenAI(api_key=api_key)
        model = os.environ.get("TRODN_OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        dimensions = os.environ.get("TRODN_OPENAI_EMBEDDING_DIMENSIONS")
        
        kwargs = {"client": client, "model": model}
        if dimensions:
            try:
                kwargs["dimensions"] = int(dimensions)
            except ValueError:
                pass
        
        return OpenAIEmbeddingProvider(**kwargs)
    
    return None


def _create_default_llm_client():
    """Create default LLM client from environment variables."""
    api_key = os.environ.get("OPENAI_API_KEY")
    
    if api_key:
        from trodn_integrations.llm_providers.openai import OpenAIClient
        return OpenAIClient(api_key=api_key)
    
    return None


def create_local_trodn(config: TrodnConfig) -> Trodn:
    """Create a locally backed Trodn SDK instance with concrete defaults.
    
    If OPENAI_API_KEY is set in environment and not provided in config,
    automatically creates OpenAI embedding provider and LLM client.
    """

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

        # Auto-detect defaults from environment if not provided
        embedding_provider = config.embedding_provider or _create_default_embedding_provider()
        llm_client = config.llm_client or _create_default_llm_client()

        # Alert if critical dependencies are missing
        if embedding_provider is None:
            logger.warning(
                "Embedding provider not configured. "
                "Procedure retrieval and learning features will be unavailable. "
                "Set OPENAI_API_KEY in .env or pass embedding_provider to TrodnConfig."
            )
        
        if llm_client is None:
            logger.warning(
                "LLM client not configured. "
                "Learning features (diagnosis, extraction) will be unavailable. "
                "Set OPENAI_API_KEY in .env or pass llm_client to TrodnConfig."
            )

        semantic_matcher = None
        procedure_retriever = None
        procedure_indexer = None
        procedure_matcher = None

        if embedding_provider is not None:
            embedding_repository = SQLiteEmbeddingRepository(database)

            # Shared by retrieval and candidate matching.
            semantic_matcher = SemanticMatcher(
                embedding_provider=embedding_provider,
                embedding_repository=embedding_repository,
                procedure_repository=procedure_repository,
            )


            procedure_retriever = HybridProcedureRetriever(
                procedure_repository=procedure_repository,
                semantic_matcher=semantic_matcher,
                event_repository=event_repository,
                outcome_repository=outcome_repository,
                diagnosis_repository=diagnosis_repository,
                applicability_policy=config.applicability_policy or ApplicabilityPolicy(),
                selection_policy=config.selection_policy or SelectionPolicy(),
            )

            procedure_matcher = HybridProcedureMatcher(
                procedure_repository=procedure_repository,
                semantic_matcher=semantic_matcher,
            )

            procedure_indexer = ProcedureEmbeddingIndexer(
                procedure_repository=procedure_repository,
                embedding_repository=embedding_repository,
                embedding_provider=embedding_provider,
            )

        learning_coordinator = None

        if embedding_provider is not None and llm_client is not None:
            # Use provided components or apply defaults
            rule_based_generator = (
                config.rule_based_generator
                or RuleBasedDiagnosisGenerator()
            )

            llm_model = os.environ.get("TRODN_OPENAI_MODEL", "gpt-4o-mini")
            
            llm_based_generator = (
                config.llm_based_generator
                or LLMBasedDiagnosisGenerator(
                    client=llm_client,
                    model=llm_model,
                )
            )

            extractor = (
                config.extractor
                or LLMProcedureExtractor(
                    client=llm_client,
                    model=llm_model,
                )
            )

            learning_policy = (
                config.learning_policy
                or LearningPolicy(procedure_retriever=procedure_retriever)
            )

            validator = config.validator or DefaultProcedureValidator()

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
                extractor=extractor,
                matcher=procedure_matcher,
                event_repository=event_repository,
                outcome_repository=outcome_repository,
                procedure_indexer=procedure_indexer,
                semantic_index=semantic_matcher,
                rule_based_generator=rule_based_generator,
                llm_based_generator=llm_based_generator,
                learning_policy=learning_policy,
                validator=validator,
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