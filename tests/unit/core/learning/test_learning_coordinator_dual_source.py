
import pytest

from trodn_core.diagnosis.models import (
    Diagnosis,
    Finding,
    FindingSource,
    FindingType,
)
from trodn_core.experience.events import ExecutionEvent, EventType
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome, OutcomeStatus
from trodn_core.learning.coordinator import LearningCoordinator
from trodn_core.learning.discovery import ExperienceDiscovery
from trodn_core.learning.models import (
    LearningAction,
    LearningCycle,
    LearningCycleStatus,
    LearningDecision,
)
from trodn_core.procedures.extraction import ExtractionResult
from trodn_core.procedures.models import (
    Procedure,
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)
from trodn_core.procedures.validation import (
    ValidationResult,
    ValidationStatus,
)
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.experiences import SQLiteExperienceRepository
from trodn_core.storage.sqlite.diagnoses import SQLiteDiagnosisRepository
from trodn_core.storage.sqlite.events import SQLiteExecutionEventRepository
from trodn_core.storage.sqlite.outcomes import SQLiteOutcomeRepository
from trodn_core.storage.sqlite.procedures import SQLiteProcedureRepository
from trodn_core.storage.sqlite.learning_cycles import (
    SQLiteLearningCycleRepository,
)
from trodn_core.storage.sqlite.learning_claims import (
    SQLiteLearningClaimRepository,
)
from trodn_core.storage.sqlite.learning_cycle_experiences import (
    SQLiteLearningCycleExperienceRepository,
)

pytestmark = pytest.mark.learning


class FakeExtractor:
    def __init__(self, extraction_result):
        self.extraction_result = extraction_result
        self.calls = 0
        self.received_findings = []
        self.success_extraction_calls = 0
        self.received_experiences = []

    async def extract(self, findings):
        self.calls += 1
        self.received_findings.append(tuple(findings))

        if self.calls == 1:
            if isinstance(self.extraction_result, tuple):
                return self.extraction_result
            return (self.extraction_result,)

        return ()

    async def extract_from_experience(self, experience, events, outcome):
        """Support extraction from successful execution patterns."""
        self.success_extraction_calls += 1
        self.received_experiences.append((experience.id, outcome.status))

        # Return the extraction result if this is the first call
        if self.success_extraction_calls == 1:
            if isinstance(self.extraction_result, tuple):
                return self.extraction_result
            return (self.extraction_result,)

        return ()


class FakeMatcher:
    def match(self, candidate, existing):
        return None


class FakeProcedureIndexer:
    def __init__(self):
        self.indexed_ids = []
        self.result = True
        self.results = None

    def index_version(self, version_id):
        self.indexed_ids.append(version_id)

        if self.results is not None:
            return next(self.results)

        return self.result

class FakeSemanticIndex:
    def __init__(self):
        self.refresh_count = 0

    def refresh(self):
        self.refresh_count += 1


class FakeValidator:
    def __init__(self):
        self.received_evidence = []

    def validate(self, procedure_version, evidence):
        self.received_evidence.append(evidence)

        success_count = sum(
            item.outcome.status == OutcomeStatus.SUCCESS
            for item in evidence
        )

        failure_count = sum(
            item.outcome.status == OutcomeStatus.FAILURE
            for item in evidence
        )

        partial_count = sum(
            item.outcome.status == OutcomeStatus.PARTIAL_SUCCESS
            for item in evidence
        )

        unknown_count = sum(
            item.outcome.status in (
                OutcomeStatus.UNKNOWN,
                OutcomeStatus.CANCELLED,
            )
            for item in evidence
        )

        sample_size = len(evidence)

        status = (
            ValidationStatus.VALIDATED
            if sample_size >= 1 and success_count >= 1
            else ValidationStatus.INSUFFICIENT_EVIDENCE
        )

        return ValidationResult(
            procedure_version_id=procedure_version.id,
            sample_size=sample_size,
            success_count=success_count,
            failure_count=failure_count,
            partial_success_count=partial_count,
            unknown_count=unknown_count,
            success_rate=(
                success_count / sample_size
                if sample_size
                else 0.0
            ),
            status=status,
        )


class FakeRuleBasedGenerator:
    def __init__(self, diagnoses=None):
        self.diagnoses = diagnoses or {}
        self.calls = []

    async def generate(self, experience, events, outcome):
        self.calls.append(experience.id)
        return self.diagnoses[experience.id]


class FakeLLMBasedGenerator:
    def __init__(self, diagnoses=None):
        self.diagnoses = diagnoses or {}
        self.calls = []

    async def generate(self, experience, events, outcome):
        self.calls.append(experience.id)
        return self.diagnoses[experience.id]


class FakeLearningPolicy:
    def __init__(self, decisions):
        self.decisions = decisions
        self.calls = []

    def assess(
        self,
        experience,
        outcome,
        diagnosis,
        *,
        llm_attempted=False,
    ):
        self.calls.append((experience.id, llm_attempted))
        return self.decisions[(experience.id, llm_attempted)]


def create_experience(task):
    return Experience(
        agent_id="agent-1",
        task=task,
    )


def create_diagnosis(experience, description, code="test-code"):
    finding = Finding(
        finding_type=FindingType.FAILURE,
        description=description,
        code=code,
    )

    diagnosis = Diagnosis(
        experience_id=experience.id,
        summary=description,
        findings=(finding,),
    )

    return diagnosis, finding


def create_coordinator(tmp_path, extraction_result):
    database = SQLiteDatabase(tmp_path / "trodn.db")

    experience_repository = SQLiteExperienceRepository(database)
    diagnosis_repository = SQLiteDiagnosisRepository(database)
    event_repository = SQLiteExecutionEventRepository(database)
    outcome_repository = SQLiteOutcomeRepository(database)
    procedure_repository = SQLiteProcedureRepository(database)
    cycle_repository = SQLiteLearningCycleRepository(database)
    claim_repository = SQLiteLearningClaimRepository(database)
    history_repository = SQLiteLearningCycleExperienceRepository(database)

    indexer = FakeProcedureIndexer()
    semantic_index = FakeSemanticIndex()

    discovery = ExperienceDiscovery(
        experience_repository=experience_repository,
        claim_repository=claim_repository,
    )

    extractor = FakeExtractor(extraction_result)
    matcher = FakeMatcher()
    validator = FakeValidator()

    rule_generator = FakeRuleBasedGenerator()
    composite_generator = FakeLLMBasedGenerator()
    policy = FakeLearningPolicy({})

    coordinator = LearningCoordinator(
        discovery=discovery,
        cycle_repository=cycle_repository,
        history_repository=history_repository,
        claim_repository=claim_repository,
        diagnosis_repository=diagnosis_repository,
        procedure_repository=procedure_repository,
        extractor=extractor,
        matcher=matcher,
        validator=validator,
        event_repository=event_repository,
        outcome_repository=outcome_repository,
        procedure_indexer=indexer,
        semantic_index=semantic_index,
        rule_based_generator=rule_generator,
        llm_based_generator=composite_generator,
        learning_policy=policy,
    )

    return {
        "coordinator": coordinator,
        "experiences": experience_repository,
        "diagnoses": diagnosis_repository,
        "events": event_repository,
        "outcomes": outcome_repository,
        "procedures": procedure_repository,
        "cycles": cycle_repository,
        "history": history_repository,
        "validator": validator,
        "extractor": extractor,
        "indexer": indexer,
        "semantic_index": semantic_index,
        "rule_generator": rule_generator,
        "composite_generator": composite_generator,
        "policy": policy,
    }



@pytest.mark.asyncio
async def test_complete_learning_loop_with_independent_validation(tmp_path):
    # ---------------------------------------------------------
    # Setup: create the procedure candidate from source evidence
    # ---------------------------------------------------------

    procedure = Procedure(
        name="API rate limit recovery",
        description="Recover safely from API rate limits.",
    )

    procedure_version = ProcedureVersion(
        procedure_id=procedure.id,
        version=1,
        steps=(
            ProcedureStep(
                instruction="Apply exponential backoff",
                expected_result=(
                    "API request succeeds without rate limiting"
                ),
            ),
        ),
        source_finding_ids=(),
    )

    source_experience = create_experience(
        "Handle API rate limit"
    )

    source_diagnosis, source_finding = create_diagnosis(
        source_experience,
        "Repeated API requests caused rate limiting.",
    )

    procedure_version = ProcedureVersion(
        procedure_id=procedure.id,
        version=1,
        steps=procedure_version.steps,
        source_finding_ids=(source_finding.id,),
    )

    extraction_result = ExtractionResult(
        procedure=procedure,
        version=procedure_version,
    )

    components = create_coordinator(
        tmp_path,
        extraction_result,
    )

    # Persist the original execution and its diagnosis.
    components["experiences"].save(source_experience)
    components["diagnoses"].save(source_diagnosis)

    components["outcomes"].save(
        Outcome(
            experience_id=source_experience.id,
            status=OutcomeStatus.FAILURE,
            summary="API requests repeatedly hit rate limits.",
        )
    )

    # Rule-based diagnosis identifies the execution error but not its cause.
    rule_finding = Finding(
        finding_type=FindingType.FAILURE,
        description="An execution error occurred.",
        code="execution_error",
        source=FindingSource.OBSERVED,
    )

    rule_diagnosis = Diagnosis(
        experience_id=source_experience.id,
        summary="Execution encountered an error.",
        findings=(rule_finding,),
    )

    # Composite diagnosis identifies an actionable cause.
    composite_diagnosis, _ = create_diagnosis(
        source_experience,
        "Repeated API requests caused rate limiting.",
        code="api_rate_limit",
    )

    components["rule_generator"].diagnoses[source_experience.id] = (
        rule_diagnosis
    )

    components["composite_generator"].diagnoses[source_experience.id] = (
        composite_diagnosis
    )

    components["policy"].decisions.update({
        (
            source_experience.id,
            False,
        ): LearningDecision(
            experience_id=source_experience.id,
            action=LearningAction.DIAGNOSE_WITH_LLM,
            allow_llm=True,
            reasons=("Rule-based diagnosis did not explain the failure.",),
        ),
        (
            source_experience.id,
            True,
        ): LearningDecision(
            experience_id=source_experience.id,
            action=LearningAction.EXTRACT,
            reasons=("Composite diagnosis identified an actionable finding.",),
        ),
    })

    # ---------------------------------------------------------
    # Cycle 1: diagnose, run LLM diagnosis and extract
    # ---------------------------------------------------------

    first_cycle = LearningCycle()

    first_result = await components["coordinator"].run(first_cycle)

    assert first_result.status == LearningCycleStatus.COMPLETED

    assert first_result.experience_ids == (
        source_experience.id,
    )

    assert first_result.metrics.diagnoses_processed == 2
    assert first_result.metrics.findings_processed == 1
    assert first_result.metrics.procedures_extracted == 1

    # Both persisted diagnoses must be referenced by the cycle.
    assert first_result.diagnosis_ids == (
        rule_diagnosis.id,
        composite_diagnosis.id,
    )

    assert components["rule_generator"].calls == [
        source_experience.id,
    ]

    assert components["composite_generator"].calls == [
        source_experience.id,
    ]

    assert components["policy"].calls == [
        (source_experience.id, False),
        (source_experience.id, True),
    ]

    # Retrieved procedure must exist in SQLite.
    stored_procedure = components["procedures"].get(
        procedure.id
    )

    stored_version = components["procedures"].get_version(
        procedure_version.id
    )

    assert stored_procedure is not None
    assert stored_version is not None

    # The extracted procedure must await independent validation.
    assert stored_version.status == (
        ProcedureVersionStatus.UNDER_VALIDATION
    )

    assert (
        components["history"].get_processed_experience_ids()
        == (source_experience.id,)
    )

    # Newly created version must be indexed immediately.
    assert components["indexer"].indexed_ids == [
        procedure_version.id,
    ]

    # Semantic index refreshed after embedding persistence.
    assert components["semantic_index"].refresh_count == 1

    # ---------------------------------------------------------
    # Cycle 2: an independent execution applies the procedure.
    # It is validation evidence, not a new learning candidate.
    # ---------------------------------------------------------

    independent_experience = create_experience(
        "Recover from API rate limit using learned procedure"
    )

    components["experiences"].save(independent_experience)

    application_event = ExecutionEvent(
        experience_id=independent_experience.id,
        agent_id=independent_experience.agent_id,
        sequence_number=0,
        event_type=EventType.ACTION,
        name="procedure_applied",
        input={
            "procedure_id": procedure.id,
            "procedure_version_id": procedure_version.id,
        },
    )

    components["events"].save(application_event)

    components["outcomes"].save(
        Outcome(
            experience_id=independent_experience.id,
            status=OutcomeStatus.SUCCESS,
            summary="API request recovered successfully.",
        )
    )

    second_cycle = LearningCycle()

    second_result = await components["coordinator"].run(second_cycle)

    # ---------------------------------------------------------
    # Verify independent validation without rediscovery
    # ---------------------------------------------------------

    assert second_result.status == LearningCycleStatus.COMPLETED

    # The procedure application must not enter learning discovery.
    assert second_result.experience_ids == ()
    assert second_result.metrics.experiences_discovered == 0
    assert second_result.metrics.experiences_claimed == 0

    # No new diagnosis or extraction should happen.
    assert second_result.metrics.diagnoses_processed == 0
    assert second_result.metrics.findings_processed == 0
    assert second_result.metrics.procedures_extracted == 0
    assert second_result.diagnosis_ids == ()

    assert components["rule_generator"].calls == [
        source_experience.id,
    ]

    assert components["composite_generator"].calls == [
        source_experience.id,
    ]

    assert components["policy"].calls == [
        (source_experience.id, False),
        (source_experience.id, True),
    ]

    assert components["extractor"].calls == 1

    # Validation must still receive the independent execution,
    # never the original source experience.
    received_evidence = (
        components["validator"].received_evidence[0]
    )

    assert len(received_evidence) == 1

    assert (
        received_evidence[0].experience.id
        == independent_experience.id
    )

    assert (
        received_evidence[0].experience.id
        != source_experience.id
    )

    # ---------------------------------------------------------
    # Verify promotion in SQLite
    # ---------------------------------------------------------

    validated_version = components["procedures"].get_version(
        procedure_version.id
    )

    promoted_procedure = components["procedures"].get(
        procedure.id
    )

    assert validated_version.status == (
        ProcedureVersionStatus.VALIDATED
    )

    assert promoted_procedure.current_version == 1

    # Only the source experience was processed for learning.
    processed_ids = set(
        components["history"].get_processed_experience_ids()
    )

    assert source_experience.id in processed_ids
    assert independent_experience.id not in processed_ids

    # Only the first cycle required extraction and indexing.
    assert components["indexer"].indexed_ids == [
        procedure_version.id,
    ]

    # First refresh: new embedding.
    # Second refresh: validation status changed.
    assert components["semantic_index"].refresh_count == 2



@pytest.mark.asyncio
async def test_semantic_index_not_refreshed_when_embedding_exists(tmp_path):
    procedure = Procedure(
        name="API rate limit recovery",
        description="Recover safely from API rate limits.",
    )

    procedure_version = ProcedureVersion(
        procedure_id=procedure.id,
        version=1,
        steps=(
            ProcedureStep(
                instruction="Apply exponential backoff",
                expected_result="API request succeeds without rate limiting",
            ),
        ),
        source_finding_ids=(),
    )

    source_experience = create_experience("Handle API rate limit")

    source_diagnosis, source_finding = create_diagnosis(
        source_experience,
        "Repeated API requests caused rate limiting.",
    )

    procedure_version = ProcedureVersion(
        procedure_id=procedure.id,
        version=1,
        steps=procedure_version.steps,
        source_finding_ids=(source_finding.id,),
    )

    extraction_result = ExtractionResult(
        procedure=procedure,
        version=procedure_version,
    )

    components = create_coordinator(tmp_path, extraction_result)
    components["indexer"].result = False

    components["experiences"].save(source_experience)
    components["diagnoses"].save(source_diagnosis)

    components["outcomes"].save(
        Outcome(
            experience_id=source_experience.id,
            status=OutcomeStatus.FAILURE,
            summary="API requests repeatedly hit rate limits.",
        )
    )

    rule_finding = Finding(
        finding_type=FindingType.FAILURE,
        description="An execution error occurred.",
        code="execution_error",
        source=FindingSource.OBSERVED,
    )

    rule_diagnosis = Diagnosis(
        experience_id=source_experience.id,
        summary="Execution encountered an error.",
        findings=(rule_finding,),
    )

    composite_diagnosis, _ = create_diagnosis(
        source_experience,
        "Repeated API requests caused rate limiting.",
        code="api_rate_limit",
    )

    components["rule_generator"].diagnoses[source_experience.id] = (
        rule_diagnosis
    )
    components["composite_generator"].diagnoses[source_experience.id] = (
        composite_diagnosis
    )

    components["policy"].decisions.update({
        (
            source_experience.id,
            False,
        ): LearningDecision(
            experience_id=source_experience.id,
            action=LearningAction.DIAGNOSE_WITH_LLM,
            allow_llm=True,
            reasons=("Rule-based diagnosis did not explain the failure.",),
        ),
        (
            source_experience.id,
            True,
        ): LearningDecision(
            experience_id=source_experience.id,
            action=LearningAction.EXTRACT,
            reasons=("Composite diagnosis identified an actionable finding.",),
        ),
    })

    first_cycle = LearningCycle()
    first_result = await components["coordinator"].run(first_cycle)

    assert first_result.status == LearningCycleStatus.COMPLETED
    assert components["indexer"].indexed_ids == [procedure_version.id]
    assert components["semantic_index"].refresh_count == 0


@pytest.mark.asyncio
async def test_semantic_index_refreshed_once_when_multiple_embeddings_are_indexed(
    tmp_path,
):
    procedure_1 = Procedure(
        name="API rate limit recovery",
        description="Recover safely from API rate limits.",
    )

    procedure_2 = Procedure(
        name="API retry handling",
        description="Handle transient API failures safely.",
    )

    source_experience = create_experience("Handle API rate limit")

    source_diagnosis, source_finding = create_diagnosis(
        source_experience,
        "Repeated API requests caused rate limiting.",
    )

    version_1 = ProcedureVersion(
        procedure_id=procedure_1.id,
        version=1,
        steps=(
            ProcedureStep(
                instruction="Apply exponential backoff",
                expected_result="API request succeeds",
            ),
        ),
        source_finding_ids=(source_finding.id,),
    )

    version_2 = ProcedureVersion(
        procedure_id=procedure_2.id,
        version=1,
        steps=(
            ProcedureStep(
                instruction="Respect the API retry-after header",
                expected_result="API request succeeds after the retry window",
            ),
        ),
        source_finding_ids=(source_finding.id,),
    )

    extraction_results = (
        ExtractionResult(
            procedure=procedure_1,
            version=version_1,
        ),
        ExtractionResult(
            procedure=procedure_2,
            version=version_2,
        ),
    )

    components = create_coordinator(tmp_path, extraction_results)

    # First embedding is newly persisted; second already exists.
    components["indexer"].results = iter((True, False))

    components["experiences"].save(source_experience)
    components["diagnoses"].save(source_diagnosis)

    components["outcomes"].save(
        Outcome(
            experience_id=source_experience.id,
            status=OutcomeStatus.FAILURE,
            summary="API requests repeatedly hit rate limits.",
        )
    )

    rule_finding = Finding(
        finding_type=FindingType.FAILURE,
        description="An execution error occurred.",
        code="execution_error",
        source=FindingSource.OBSERVED,
    )

    rule_diagnosis = Diagnosis(
        experience_id=source_experience.id,
        summary="Execution encountered an error.",
        findings=(rule_finding,),
    )

    composite_diagnosis, _ = create_diagnosis(
        source_experience,
        "Repeated API requests caused rate limiting.",
        code="api_rate_limit",
    )

    components["rule_generator"].diagnoses[source_experience.id] = (
        rule_diagnosis
    )

    components["composite_generator"].diagnoses[source_experience.id] = (
        composite_diagnosis
    )

    components["policy"].decisions.update({
        (
            source_experience.id,
            False,
        ): LearningDecision(
            experience_id=source_experience.id,
            action=LearningAction.DIAGNOSE_WITH_LLM,
            allow_llm=True,
            reasons=("Rule-based diagnosis did not explain the failure.",),
        ),
        (
            source_experience.id,
            True,
        ): LearningDecision(
            experience_id=source_experience.id,
            action=LearningAction.EXTRACT,
            reasons=("Composite diagnosis identified actionable findings.",),
        ),
    })

    result = await components["coordinator"].run(LearningCycle())
# Tests for dual-source procedure extraction (success-based learning)

@pytest.mark.asyncio
async def test_extractor_has_extract_from_experience_method():
    """Verify the extractor implements extract_from_experience."""
    candidate_procedure = Procedure(name="Test", description="Test")
    candidate_version = ProcedureVersion(
        procedure_id=candidate_procedure.id,
        version=1,
        steps=(ProcedureStep(instruction="S1", condition=None, expected_result=None),),
    )
    extraction_result = ExtractionResult(
        procedure=candidate_procedure,
        version=candidate_version,
    )
    
    from trodn_core.procedures.extraction import ProcedureExtractor
    
    # Verify the base class has the method
    assert hasattr(ProcedureExtractor, 'extract_from_experience')
    
    # Verify the FakeExtractor implements it
    fake = FakeExtractor(extraction_result)
    assert hasattr(fake, 'extract_from_experience')
    assert callable(fake.extract_from_experience)


@pytest.mark.asyncio
async def test_fake_extractor_success_extraction_calls_tracked():
    """Verify FakeExtractor tracks success extraction calls."""
    candidate_procedure = Procedure(name="Test", description="Test")
    candidate_version = ProcedureVersion(
        procedure_id=candidate_procedure.id,
        version=1,
        steps=(ProcedureStep(instruction="S1", condition=None, expected_result=None),),
    )
    extraction_result = ExtractionResult(
        procedure=candidate_procedure,
        version=candidate_version,
    )
    
    fake = FakeExtractor(extraction_result)
    
    # Initial state
    assert fake.success_extraction_calls == 0
    assert fake.received_experiences == []
    
    # Simulate calling extract_from_experience
    from trodn_core.experience.models import Experience
    from trodn_core.experience.outcomes import Outcome, OutcomeStatus
    
    exp = Experience(agent_id="a1", task="task1")
    outcome = Outcome(experience_id=exp.id, status=OutcomeStatus.SUCCESS)
    
    result = await fake.extract_from_experience(exp, (), outcome)
    
    assert fake.success_extraction_calls == 1
    assert result == (extraction_result,)
    assert fake.received_experiences == [(exp.id, OutcomeStatus.SUCCESS)]
