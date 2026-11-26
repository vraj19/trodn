
from types import SimpleNamespace

import pytest

from trodn_core.experience.events import ExecutionEvent, EventType
from trodn_core.experience.models import Experience
from trodn_core.experience.outcomes import Outcome, OutcomeStatus
from trodn_core.learning import coordinator
from trodn_core.learning.coordinator import LearningCoordinator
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


pytestmark = pytest.mark.procedures


class FakeProcedureRepository:
    def __init__(self, procedure, version):
        self.procedures = [procedure]
        self.versions = [version]
        self.updated_versions = []
        self.updated_procedures = []

    def get_versions_by_status(self, status):
        return tuple(
            version
            for version in self.versions
            if version.status == status
        )

    def get(self, procedure_id):
        return next(
            (p for p in self.procedures if p.id == procedure_id),
            None,
        )

    def update_version(self, version):
        self.updated_versions.append(version)
        self.versions = [
            version if item.id == version.id else item
            for item in self.versions
        ]

    def update(self, procedure):
        self.updated_procedures.append(procedure)
        self.procedures = [
            procedure if item.id == procedure.id else item
            for item in self.procedures
        ]


class FakeHistoryRepository:
    def __init__(self, processed_ids=()):
        self.processed_ids = tuple(processed_ids)

    def get_processed_experience_ids(self):
        return self.processed_ids


class FakeExperienceRepository:
    def __init__(self, experiences=()):
        self.experiences = {
            experience.id: experience
            for experience in experiences
        }

    def get_many(self, experience_ids):
        return tuple(
            self.experiences[experience_id]
            for experience_id in experience_ids
            if experience_id in self.experiences
        )


class FakeDiagnosisRepository:
    def __init__(self, diagnoses=()):
        self.diagnoses = tuple(diagnoses)

    def get_by_experience_ids(self, experience_ids):
        return tuple(
            diagnosis
            for diagnosis in self.diagnoses
            if diagnosis.experience_id in experience_ids
        )


class FakeEventRepository:
    def __init__(self, events=()):
        self.events = tuple(events)

    def get_by_name(self, name):
        return tuple(
            event
            for event in self.events
            if event.name == name
        )


class FakeOutcomeRepository:
    def __init__(self, outcomes=None):
        self.outcomes = outcomes or {}

    def get_by_experience_id(self, experience_id):
        return self.outcomes.get(experience_id)


class FakeValidator:
    def __init__(self, status):
        self.status = status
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
            status=self.status,
        )

class FakeSemanticIndex:
    def __init__(self):
        self.refresh_count = 0

    def refresh(self):
        self.refresh_count += 1


def create_experience(task="Handle API rate limit"):
    return Experience(
        agent_id="agent-1",
        task=task,
    )


def create_version(procedure, source_finding_ids=(), version=2):
    return ProcedureVersion(
        procedure_id=procedure.id,
        version=version,
        steps=(
            ProcedureStep("Apply exponential backoff"),
        ),
        status=ProcedureVersionStatus.UNDER_VALIDATION,
        source_finding_ids=tuple(source_finding_ids),
    )


def create_application_event(experience, version_id):
    return ExecutionEvent(
        experience_id=experience.id,
        agent_id=experience.agent_id,
        sequence_number=0,
        event_type=EventType.ACTION,
        name="procedure_applied",
        input={
            "procedure_version_id": version_id,
        },
    )


def create_diagnosis(experience_id, finding_id):
    finding = SimpleNamespace(id=finding_id)

    return SimpleNamespace(
        experience_id=experience_id,
        findings=(finding,),
    )


def create_coordinator(
    validation_status,
    experiences=(),
    events=(),
    outcomes=None,
    source_experiences=(),
    current_version=1,
    version_number=2,
):
    procedure = Procedure(
        name="API recovery",
        description="Recover from API rate limits.",
        current_version=current_version,
    )

    version = create_version(
        procedure,
        source_finding_ids=("source-finding-1",),
        version=version_number,
    )

    # Resolve event fixtures after the version exists.
    if callable(events):
        events = events(version)

    diagnoses = tuple(
        create_diagnosis(
            experience.id,
            "source-finding-1",
        )
        for experience in source_experiences
    )

    all_experiences = {
        experience.id: experience
        for experience in (*experiences, *source_experiences)
    }

    coordinator = LearningCoordinator.__new__(LearningCoordinator)

    coordinator.discovery = SimpleNamespace(
        experience_repository=FakeExperienceRepository(
            all_experiences.values()
        )
    )
    coordinator.procedure_repository = FakeProcedureRepository(
        procedure,
        version,
    )
    coordinator.history_repository = FakeHistoryRepository(
        experience.id for experience in source_experiences
    )
    coordinator.diagnosis_repository = FakeDiagnosisRepository(
        diagnoses
    )
    coordinator.event_repository = FakeEventRepository(events)
    coordinator.outcome_repository = FakeOutcomeRepository(outcomes)
    coordinator.validator = FakeValidator(validation_status)
    coordinator.semantic_index = FakeSemanticIndex()

    return coordinator, procedure, version


def success_outcome(experience):
    return Outcome(
        experience_id=experience.id,
        status=OutcomeStatus.SUCCESS,
    )


def test_source_experiences_are_excluded_from_validation():
    source = create_experience("Original training execution")
    independent = create_experience("Independent execution")

    coordinator, _, version = create_coordinator(
        ValidationStatus.VALIDATED,
        experiences=(source, independent),
        events=lambda version: (
            create_application_event(source, version.id),
            create_application_event(independent, version.id),
        ),
        outcomes={
            source.id: success_outcome(source),
            independent.id: success_outcome(independent),
        },
        source_experiences=(source,),
    )

    count = coordinator._validate_existing_versions()

    evidence = coordinator.validator.received_evidence[0]

    assert count == 1
    assert len(evidence) == 1
    assert evidence[0].experience.id == independent.id


def test_independent_execution_is_used_for_validation():
    experience = create_experience()

    coordinator, _, version = create_coordinator(
        ValidationStatus.VALIDATED,
        experiences=(experience,),
        events=lambda version: (
            create_application_event(experience, version.id),
        ),
        outcomes={
            experience.id: success_outcome(experience),
        },
    )

    count = coordinator._validate_existing_versions()

    assert count == 1
    assert len(coordinator.validator.received_evidence[0]) == 1


def test_execution_using_another_version_is_ignored():
    experience = create_experience()

    coordinator, _, version = create_coordinator(
        ValidationStatus.INSUFFICIENT_EVIDENCE,
        experiences=(experience,),
        events=(
            create_application_event(experience, "another-version"),
        ),
        outcomes={
            experience.id: success_outcome(experience),
        },
    )

    count = coordinator._validate_existing_versions()

    assert count == 0
    assert coordinator.validator.received_evidence == []


def test_execution_without_outcome_is_ignored():
    experience = create_experience()

    coordinator, _, version = create_coordinator(
        ValidationStatus.INSUFFICIENT_EVIDENCE,
        experiences=(experience,),
        events=lambda version: (
            create_application_event(experience, version.id),
        ),
        outcomes={},
    )

    count = coordinator._validate_existing_versions()

    assert count == 0
    assert coordinator.validator.received_evidence == [()]


def test_insufficient_evidence_leaves_version_under_validation():
    experience = create_experience()

    coordinator, _, version = create_coordinator(
        ValidationStatus.INSUFFICIENT_EVIDENCE,
        experiences=(experience,),
        events=lambda version: (
            create_application_event(experience, version.id),
        ),
        outcomes={
            experience.id: success_outcome(experience),
        },
    )

    count = coordinator._validate_existing_versions()

    assert count == 0
    assert coordinator.procedure_repository.updated_versions == []
    assert version.status == ProcedureVersionStatus.UNDER_VALIDATION
    assert coordinator.semantic_index.refresh_count == 0


def test_needs_refinement_returns_version_to_draft():
    experience = create_experience()

    coordinator, _, version = create_coordinator(
        ValidationStatus.NEEDS_REFINEMENT,
        experiences=(experience,),
        events=lambda version: (
            create_application_event(experience, version.id),
        ),
        outcomes={
            experience.id: Outcome(
                experience_id=experience.id,
                status=OutcomeStatus.FAILURE,
            ),
        },
    )

    count = coordinator._validate_existing_versions()

    assert count == 0
    assert (
        coordinator.procedure_repository.updated_versions[0].status
        == ProcedureVersionStatus.DRAFT
    )
    assert coordinator.semantic_index.refresh_count == 1


def test_validated_version_is_promoted():
    experience = create_experience()

    coordinator, procedure, version = create_coordinator(
        ValidationStatus.VALIDATED,
        experiences=(experience,),
        events=lambda version: (
            create_application_event(experience, version.id),
        ),
        outcomes={
            experience.id: success_outcome(experience),
        },
    )

    count = coordinator._validate_existing_versions()

    assert count == 1

    updated_version = (
        coordinator.procedure_repository.updated_versions[0]
    )
    updated_procedure = (
        coordinator.procedure_repository.updated_procedures[0]
    )

    assert updated_version.status == ProcedureVersionStatus.VALIDATED
    assert updated_procedure.current_version == version.version
    assert procedure.current_version == 1
    assert coordinator.semantic_index.refresh_count == 1


def test_older_validated_version_does_not_replace_current_version():
    experience = create_experience()

    coordinator, procedure, version = create_coordinator(
        ValidationStatus.VALIDATED,
        experiences=(experience,),
        events=lambda version: (
            create_application_event(experience, version.id),
        ),
        outcomes={
            experience.id: success_outcome(experience),
        },
        current_version=3,
        version_number=2,
    )

    count = coordinator._validate_existing_versions()

    assert count == 1
    assert coordinator.procedure_repository.updated_procedures == []
    assert procedure.current_version == 3
    assert coordinator.semantic_index.refresh_count == 1


def test_no_validation_occurs_without_matching_application_events():
    coordinator, _, _ = create_coordinator(
        ValidationStatus.INSUFFICIENT_EVIDENCE,
    )

    count = coordinator._validate_existing_versions()

    assert count == 0
    assert coordinator.validator.received_evidence == []


def test_validator_result_for_wrong_version_is_rejected():
    experience = create_experience()

    coordinator, _, version = create_coordinator(
        ValidationStatus.INSUFFICIENT_EVIDENCE,
        experiences=(experience,),
        events=lambda version: (
            create_application_event(experience, version.id),
        ),
        outcomes={
            experience.id: success_outcome(experience),
        },
    )

    class IncorrectValidator:
        def validate(self, procedure_version, evidence):
            return ValidationResult(
                procedure_version_id="wrong-version",
                sample_size=0,
                success_count=0,
                failure_count=0,
                partial_success_count=0,
                unknown_count=0,
                success_rate=0.0,
                status=ValidationStatus.INSUFFICIENT_EVIDENCE,
            )

    coordinator.validator = IncorrectValidator()

    with pytest.raises(ValueError, match="different procedure version"):
        coordinator._validate_existing_versions()
