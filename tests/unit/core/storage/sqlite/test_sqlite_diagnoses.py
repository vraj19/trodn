
import sqlite3

import pytest

from trodn_core.diagnosis.models import (
    Diagnosis,
    Finding,
    FindingSource,
    FindingType,
)
from trodn_core.experience.models import Experience
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.diagnoses import (
    SQLiteDiagnosisRepository,
)
from trodn_core.storage.sqlite.experiences import (
    SQLiteExperienceRepository,
)


pytestmark = pytest.mark.sqlite


@pytest.fixture
def repositories(tmp_path):
    database = SQLiteDatabase(tmp_path / "trodn.db")

    experience_repository = SQLiteExperienceRepository(database)
    diagnosis_repository = SQLiteDiagnosisRepository(database)

    return experience_repository, diagnosis_repository


@pytest.fixture
def experience(repositories):
    experience_repository, _ = repositories

    item = Experience(
        agent_id="agent-1",
        task="Research a topic",
    )

    experience_repository.save(item)

    return item


def test_save_and_get_diagnosis(repositories, experience):
    _, repository = repositories

    diagnosis = Diagnosis(
        experience_id=experience.id,
        summary="Execution completed successfully.",
        evaluator="test-evaluator",
    )

    repository.save(diagnosis)

    assert repository.get(diagnosis.id) == diagnosis


def test_save_and_retrieve_findings(repositories, experience):
    _, repository = repositories

    findings = (
        Finding(
            finding_type=FindingType.SUCCESS,
            description="Tool returned expected output.",
            source=FindingSource.OBSERVED,
            evidence_event_ids=("event-1",),
            code="test-code",
        ),
        Finding(
            finding_type=FindingType.INEFFICIENCY,
            description="Agent made redundant tool calls.",
            source=FindingSource.INFERRED,
            confidence=0.85,
            code="test-code",
        ),
    )

    diagnosis = Diagnosis(
        experience_id=experience.id,
        findings=findings,
    )

    repository.save(diagnosis)

    retrieved = repository.get(diagnosis.id)

    assert retrieved.findings == findings
    assert retrieved.findings[0].evidence_event_ids == ("event-1",)
    assert retrieved.findings[1].confidence == 0.85


def test_get_returns_none_for_missing_diagnosis(repositories):
    _, repository = repositories

    assert repository.get("missing-id") is None


def test_get_by_experience_ids(repositories):
    experience_repository, repository = repositories

    first = Experience(agent_id="agent-1", task="Task 1")
    second = Experience(agent_id="agent-1", task="Task 2")

    experience_repository.save(first)
    experience_repository.save(second)

    diagnosis_one = Diagnosis(
        experience_id=first.id,
        summary="First diagnosis",
    )

    diagnosis_two = Diagnosis(
        experience_id=second.id,
        summary="Second diagnosis",
    )

    repository.save(diagnosis_one)
    repository.save(diagnosis_two)

    retrieved = repository.get_by_experience_ids(
        (first.id, second.id)
    )

    assert len(retrieved) == 2
    assert {item.id for item in retrieved} == {
        diagnosis_one.id,
        diagnosis_two.id,
    }


def test_get_by_experience_ids_empty_input(repositories):
    _, repository = repositories

    assert repository.get_by_experience_ids(()) == ()


def test_multiple_diagnoses_for_same_experience(repositories, experience):
    _, repository = repositories

    first = Diagnosis(
        experience_id=experience.id,
        summary="Initial diagnosis",
    )

    second = Diagnosis(
        experience_id=experience.id,
        summary="Updated diagnosis",
    )

    repository.save(first)
    repository.save(second)

    retrieved = repository.get_by_experience_ids(
        (experience.id,)
    )

    assert len(retrieved) == 2


def test_duplicate_diagnosis_id_raises(repositories, experience):
    _, repository = repositories

    diagnosis = Diagnosis(
        experience_id=experience.id,
    )

    repository.save(diagnosis)

    with pytest.raises(sqlite3.IntegrityError):
        repository.save(diagnosis)


def test_diagnosis_metadata_is_preserved(repositories, experience):
    _, repository = repositories

    diagnosis = Diagnosis(
        experience_id=experience.id,
        metadata={"model": "test-model", "tokens": 120},
    )

    repository.save(diagnosis)

    retrieved = repository.get(diagnosis.id)

    assert retrieved.metadata == diagnosis.metadata


def test_findings_order_is_preserved(repositories, experience):
    _, repository = repositories

    findings = (
        Finding(
            finding_type=FindingType.FAILURE,
            description="First finding",
            code="test-code",
        ),
        Finding(
            finding_type=FindingType.SUCCESS,
            description="Second finding",
            code="test-code",
        ),
    )

    diagnosis = Diagnosis(
        experience_id=experience.id,
        findings=findings,
    )

    repository.save(diagnosis)

    retrieved = repository.get(diagnosis.id)

    assert retrieved.findings == findings


def test_cannot_save_diagnosis_for_missing_experience(repositories):
    _, repository = repositories

    diagnosis = Diagnosis(
        experience_id="missing-experience",
    )

    with pytest.raises(sqlite3.IntegrityError):
        repository.save(diagnosis)


def test_save_rolls_back_diagnosis_when_finding_insert_fails(
    repositories,
    experience,
):
    _, repository = repositories

    existing = Diagnosis(
        experience_id=experience.id,
        findings=(
            Finding(
                id="duplicate-finding",
                finding_type=FindingType.SUCCESS,
                description="Existing finding",
                code="test-code",
            ),
        ),
    )

    repository.save(existing)

    failing = Diagnosis(
        experience_id=experience.id,
        summary="This diagnosis should not persist",
        findings=(
            Finding(
                id="duplicate-finding",
                finding_type=FindingType.FAILURE,
                description="Duplicate finding ID",
                code="test-code",
            ),
        ),
    )

    with pytest.raises(sqlite3.IntegrityError):
        repository.save(failing)

    assert repository.get(failing.id) is None
    assert repository.get(existing.id) == existing


def test_get_by_finding_ids_returns_matching_diagnoses(
    repositories,
    experience,
):
    _, repository = repositories

    diagnosis = Diagnosis(
        experience_id=experience.id,
        findings=(
            Finding(
                finding_type=FindingType.SUCCESS,
                description="First finding",
                code="test-code",
            ),
            Finding(
                finding_type=FindingType.FAILURE,
                description="Second finding",
                code="test-code",
            ),
        ),
    )

    repository.save(diagnosis)

    finding_id = diagnosis.findings[0].id

    results = repository.get_by_finding_ids((finding_id,))

    assert len(results) == 1
    assert results[0].id == diagnosis.id
    assert results[0].experience_id == experience.id


def test_get_by_finding_ids_returns_complete_diagnosis(
    repositories,
    experience,
):
    _, repository = repositories

    diagnosis = Diagnosis(
        experience_id=experience.id,
        findings=(
            Finding(
                finding_type=FindingType.SUCCESS,
                description="First finding",
                code="test-code",
            ),
            Finding(
                finding_type=FindingType.FAILURE,
                description="Second finding",
                code="test-code",
            ),
        ),
    )

    repository.save(diagnosis)

    finding_id = diagnosis.findings[0].id

    results = repository.get_by_finding_ids((finding_id,))

    assert len(results) == 1
    assert results[0].findings == diagnosis.findings


def test_get_by_finding_ids_deduplicates_diagnoses(
    repositories,
    experience,
):
    _, repository = repositories

    diagnosis = Diagnosis(
        experience_id=experience.id,
        findings=(
            Finding(
                finding_type=FindingType.SUCCESS,
                description="First finding",
                code="test-code",
            ),
            Finding(
                finding_type=FindingType.FAILURE,
                description="Second finding",
                code="test-code",
            ),
        ),
    )

    repository.save(diagnosis)

    finding_ids = tuple(
        finding.id for finding in diagnosis.findings
    )

    results = repository.get_by_finding_ids(finding_ids)

    assert len(results) == 1
    assert results[0].id == diagnosis.id


def test_get_by_finding_ids_returns_empty_for_unknown_ids(repositories):
    _, repository = repositories

    results = repository.get_by_finding_ids(("unknown-finding",))

    assert results == ()


def test_get_by_finding_ids_returns_empty_for_empty_input(repositories):
    _, repository = repositories

    assert repository.get_by_finding_ids(()) == ()


def test_get_by_finding_ids_deduplicates_input(
    repositories,
    experience,
):
    _, repository = repositories

    diagnosis = Diagnosis(
        experience_id=experience.id,
        findings=(
            Finding(
                finding_type=FindingType.SUCCESS,
                description="First finding",
                code="test-code",
            ),
        ),
    )

    repository.save(diagnosis)

    finding_id = diagnosis.findings[0].id

    results = repository.get_by_finding_ids(
        (finding_id, finding_id)
    )

    assert len(results) == 1
    assert results[0].id == diagnosis.id
