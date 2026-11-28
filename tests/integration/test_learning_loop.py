
import pytest

from trodn_core.diagnosis.models import (
    Diagnosis,
    Finding,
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
    DefaultProcedureValidator,
    ValidationResult,
    ValidationStatus,
)
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.diagnoses import SQLiteDiagnosisRepository
from trodn_core.storage.sqlite.experiences import SQLiteExperienceRepository
from trodn_core.storage.sqlite.events import SQLiteExecutionEventRepository
from trodn_core.storage.sqlite.outcomes import SQLiteOutcomeRepository
from trodn_core.storage.sqlite.procedures import SQLiteProcedureRepository
from trodn_core.storage.sqlite.learning_claims import (
    SQLiteLearningClaimRepository,
)
from trodn_core.storage.sqlite.learning_cycles import (
    SQLiteLearningCycleRepository,
)
from trodn_core.storage.sqlite.learning_cycle_experiences import (
    SQLiteLearningCycleExperienceRepository,
)


pytestmark = pytest.mark.integration


class FakeExtractor:
    """Returns a procedure during the first learning cycle."""

    def __init__(self, extraction_result):
        self.extraction_result = extraction_result
        self.calls = 0

    async def extract(self, findings):
        self.calls += 1

        if self.calls == 1:
            return (self.extraction_result,)

        return ()


class FakeMatcher:
    def match(self, candidate, existing):
        return None


class FakeProcedureIndexer:
    """Records procedure versions passed to the embedding indexer."""

    def __init__(self):
        self.indexed_ids = []

    def index_version(self, version_id):
        self.indexed_ids.append(version_id)
        return True


class FakeSemanticIndex:
    """Records semantic-index refreshes."""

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


def create_experience(task):
    return Experience(
        agent_id="agent-1",
        task=task,
    )


def create_diagnosis(experience, description):
    finding = Finding(
        finding_type=FindingType.FAILURE,
        description=description,
        code="test-code",
    )

    diagnosis = Diagnosis(
        experience_id=experience.id,
        summary=description,
        findings=(finding,),
    )

    return diagnosis, finding


class FakeRuleBasedGenerator:
    def __init__(self, diagnoses=None):
        self.diagnoses = diagnoses or {}
        self.calls = []

    async def generate(self, experience, events, outcome):
        self.calls.append(experience.id)

        diagnosis = self.diagnoses.get(experience.id)

        if diagnosis is not None:
            return diagnosis

        return Diagnosis(
            experience_id=experience.id,
            summary="No actionable findings.",
            findings=(),
        )


class FakeCompositeDiagnosisGenerator:
    def __init__(self):
        self.calls = []

    async def generate(self, experience, events, outcome):
        self.calls.append(experience.id)

        raise AssertionError(
            "Composite diagnosis should not be called in this test."
        )


class FakeLearningPolicy:
    def __init__(self, decisions=None):
        self.decisions = decisions or {}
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

        action = self.decisions.get(
            experience.id,
            LearningAction.EXTRACT,
        )

        return LearningDecision(
            experience_id=experience.id,
            action=action,
            reasons=("Test learning decision.",),
        )


def create_coordinator(
    tmp_path,
    extraction_result,
    *,
    diagnoses=None,
    decisions=None,
    use_default_validator=False,
):
    database = SQLiteDatabase(tmp_path / "trodn.db")

    experience_repository = SQLiteExperienceRepository(database)
    diagnosis_repository = SQLiteDiagnosisRepository(database)
    event_repository = SQLiteExecutionEventRepository(database)
    outcome_repository = SQLiteOutcomeRepository(database)
    procedure_repository = SQLiteProcedureRepository(database)
    cycle_repository = SQLiteLearningCycleRepository(database)
    claim_repository = SQLiteLearningClaimRepository(database)
    history_repository = SQLiteLearningCycleExperienceRepository(database)

    discovery = ExperienceDiscovery(
        experience_repository=experience_repository,
        claim_repository=claim_repository,
    )

    extractor = FakeExtractor(extraction_result)
    matcher = FakeMatcher()

    validator = (
        None if use_default_validator else FakeValidator()
    )

    indexer = FakeProcedureIndexer()
    semantic_index = FakeSemanticIndex()

    rule_based_generator = FakeRuleBasedGenerator(diagnoses)
    composite_diagnosis_generator = FakeCompositeDiagnosisGenerator()
    learning_policy = FakeLearningPolicy(decisions)

    coordinator = LearningCoordinator(
        discovery=discovery,
        cycle_repository=cycle_repository,
        history_repository=history_repository,
        claim_repository=claim_repository,
        diagnosis_repository=diagnosis_repository,
        procedure_repository=procedure_repository,
        extractor=extractor,
        matcher=matcher,
        event_repository=event_repository,
        outcome_repository=outcome_repository,
        procedure_indexer=indexer,
        semantic_index=semantic_index,
        rule_based_generator=rule_based_generator,
        composite_diagnosis_generator=composite_diagnosis_generator,
        learning_policy=learning_policy,
        validator=validator,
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
        "validator": coordinator.validator,
        "extractor": extractor,
        "indexer": indexer,
        "semantic_index": semantic_index,
        "rule_generator": rule_based_generator,
        "composite_generator": composite_diagnosis_generator,
        "policy": learning_policy,
    }


@pytest.mark.asyncio
async def test_complete_learning_loop_with_independent_validation(tmp_path):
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
        diagnoses={
            source_experience.id: source_diagnosis,
        },
        decisions={
            source_experience.id: LearningAction.EXTRACT,
        },
    )

    # Persist the original execution and its outcome.
    components["experiences"].save(source_experience)

    components["outcomes"].save(
        Outcome(
            experience_id=source_experience.id,
            status=OutcomeStatus.FAILURE,
            summary="API requests repeatedly hit rate limits.",
        )
    )

    # Cycle 1: discover the source experience and extract a procedure.
    first_result = await components["coordinator"].run(
        LearningCycle()
    )

    assert first_result.status == LearningCycleStatus.COMPLETED
    assert first_result.experience_ids == (source_experience.id,)
    assert first_result.metrics.experiences_discovered == 1
    assert first_result.metrics.procedures_extracted == 1

    stored_procedure = components["procedures"].get(procedure.id)
    stored_version = components["procedures"].get_version(
        procedure_version.id
    )

    assert stored_procedure is not None
    assert stored_version is not None

    # The extracted procedure must await independent validation.
    assert stored_version.status == (
        ProcedureVersionStatus.UNDER_VALIDATION
    )

    # The new version must be indexed and the semantic index refreshed.
    assert components["indexer"].indexed_ids == [
        procedure_version.id,
    ]
    assert components["semantic_index"].refresh_count == 1

    assert (
        components["history"].get_processed_experience_ids()
        == (source_experience.id,)
    )

    # Create an independent execution that applies the learned procedure.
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

    # Cycle 2: the application is not a new learning candidate,
    # but it must still be collected as independent validation evidence.
    second_result = await components["coordinator"].run(
        LearningCycle()
    )

    assert second_result.status == LearningCycleStatus.COMPLETED
    assert second_result.experience_ids == ()
    assert second_result.metrics.experiences_discovered == 0
    assert second_result.metrics.experiences_claimed == 0
    assert second_result.metrics.versions_validated == 1

    # The validator must receive the independent execution,
    # never the original source experience.
    received_evidence = components["validator"].received_evidence[0]

    assert len(received_evidence) == 1
    assert (
        received_evidence[0].experience.id
        == independent_experience.id
    )
    assert (
        received_evidence[0].experience.id
        != source_experience.id
    )

    validated_version = components["procedures"].get_version(
        procedure_version.id
    )

    promoted_procedure = components["procedures"].get(procedure.id)

    assert validated_version.status == (
        ProcedureVersionStatus.VALIDATED
    )
    assert promoted_procedure.current_version == 1

    # Promotion refreshes the semantic index without regenerating embeddings.
    assert components["indexer"].indexed_ids == [
        procedure_version.id,
    ]
    assert components["semantic_index"].refresh_count == 2

    # Only the original source execution was processed for learning.
    processed_ids = set(
        components["history"].get_processed_experience_ids()
    )

    assert source_experience.id in processed_ids
    assert independent_experience.id not in processed_ids

    # The independent execution never entered diagnosis or extraction.
    assert components["rule_generator"].calls == [
        source_experience.id,
    ]
    assert components["extractor"].calls == 1


@pytest.mark.asyncio
async def test_default_validator_requires_independent_evidence_across_cycles(
    tmp_path,
):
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
        diagnoses={
            source_experience.id: source_diagnosis,
        },
        decisions={
            source_experience.id: LearningAction.EXTRACT,
        },
        use_default_validator=True,
    )

    coordinator = components["coordinator"]

    assert isinstance(
        coordinator.validator,
        DefaultProcedureValidator,
    )

    components["experiences"].save(source_experience)

    components["outcomes"].save(
        Outcome(
            experience_id=source_experience.id,
            status=OutcomeStatus.FAILURE,
            summary="API requests repeatedly hit rate limits.",
        )
    )

    # Cycle 1: extract the procedure from its source experience.
    first_result = await coordinator.run(LearningCycle())

    assert first_result.status == LearningCycleStatus.COMPLETED
    assert first_result.metrics.versions_validated == 0

    stored_version = components["procedures"].get_version(
        procedure_version.id
    )

    assert stored_version.status == (
        ProcedureVersionStatus.UNDER_VALIDATION
    )

    # The extracted version should be indexed once.
    assert components["indexer"].indexed_ids == [
        procedure_version.id,
    ]
    assert components["semantic_index"].refresh_count == 1

    # Cycles 2–4: accumulate three independent successful executions.
    for execution_number in range(1, 4):
        independent_experience = create_experience(
            f"Independent API recovery execution {execution_number}"
        )

        components["experiences"].save(independent_experience)

        components["events"].save(
            ExecutionEvent(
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
        )

        components["outcomes"].save(
            Outcome(
                experience_id=independent_experience.id,
                status=OutcomeStatus.SUCCESS,
                summary="API request recovered successfully.",
            )
        )

        result = await coordinator.run(LearningCycle())

        assert result.status == LearningCycleStatus.COMPLETED
        assert result.experience_ids == ()
        assert result.metrics.experiences_discovered == 0
        assert result.metrics.experiences_claimed == 0

        stored_version = components["procedures"].get_version(
            procedure_version.id
        )

        if execution_number < 3:
            assert result.metrics.versions_validated == 0
            assert stored_version.status == (
                ProcedureVersionStatus.UNDER_VALIDATION
            )
        else:
            assert result.metrics.versions_validated == 1
            assert stored_version.status == (
                ProcedureVersionStatus.VALIDATED
            )

    assert stored_version.status == ProcedureVersionStatus.VALIDATED

    promoted_procedure = components["procedures"].get(
        procedure.id
    )

    assert promoted_procedure.current_version == 1

    # Insufficient evidence does not trigger extra indexing or refreshes.
    # Promotion refreshes the semantic index once.
    assert components["indexer"].indexed_ids == [
        procedure_version.id,
    ]
    assert components["semantic_index"].refresh_count == 2
