
import sqlite3

import pytest

from trodn_core.procedures.models import (
    Procedure,
    ProcedureOrigin,
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.procedures import (
    SQLiteProcedureRepository,
)


pytestmark = pytest.mark.sqlite


@pytest.fixture
def repository(tmp_path):
    database = SQLiteDatabase(tmp_path / "trodn.db")
    return SQLiteProcedureRepository(database)


@pytest.fixture
def procedure(repository):
    item = Procedure(
        name="Research procedure",
        description="A reusable research strategy",
        origin=ProcedureOrigin.LEARNED,
    )
    repository.save(item)
    return item


def create_version(
    procedure_id,
    version=1,
    status=ProcedureVersionStatus.DRAFT,
    source_experience_id=None,
):
    return ProcedureVersion(
        procedure_id=procedure_id,
        version=version,
        status=status,
        steps=(
            ProcedureStep(
                instruction="Understand the task",
                condition="When a task is received",
                expected_result="Task requirements identified",
                metadata={"priority": "high"},
            ),
            ProcedureStep(
                instruction="Execute the research",
                expected_result="Research completed",
            ),
        ),
        applicability=("research",),
        preconditions=("Valid task input",),
        expected_outcomes=("Relevant findings",),
        constraints=("Use reliable sources",),
        warnings=("Check source quality",),
        source_finding_ids=("finding-1",),
        source_experience_id=source_experience_id,
        metadata={"model": "test-model"},
    )

def test_save_and_get_procedure(repository):
    procedure = Procedure(
        name="Research procedure",
        description="Reusable research strategy",
    )

    repository.save(procedure)

    assert repository.get(procedure.id) == procedure


def test_get_returns_none_for_missing_procedure(repository):
    assert repository.get("missing-id") is None


def test_duplicate_procedure_id_raises(repository):
    procedure = Procedure(
        name="Research procedure",
        description="Reusable research strategy",
    )

    repository.save(procedure)

    with pytest.raises(sqlite3.IntegrityError):
        repository.save(procedure)


def test_save_and_get_version(repository, procedure):
    version = create_version(procedure.id)

    repository.save_version(version)

    assert repository.get_version(version.id) == version


def test_source_experience_id_round_trip(repository, procedure):
    version = create_version(
        procedure.id,
        source_experience_id="source-experience-1",
    )

    repository.save_version(version)

    assert (
        repository.get_version(version.id).source_experience_id
        == "source-experience-1"
    )


def test_get_version_returns_none_for_missing_version(repository):
    assert repository.get_version("missing-id") is None


def test_version_steps_order_is_preserved(repository, procedure):
    version = create_version(procedure.id)

    repository.save_version(version)

    retrieved = repository.get_version(version.id)

    assert retrieved.steps == version.steps


def test_version_metadata_and_attributes_are_preserved(
    repository,
    procedure,
):
    version = create_version(procedure.id)

    repository.save_version(version)

    retrieved = repository.get_version(version.id)

    assert retrieved.applicability == version.applicability
    assert retrieved.preconditions == version.preconditions
    assert retrieved.expected_outcomes == version.expected_outcomes
    assert retrieved.constraints == version.constraints
    assert retrieved.warnings == version.warnings
    assert retrieved.source_finding_ids == version.source_finding_ids
    assert retrieved.metadata == version.metadata
    assert retrieved.steps[0].metadata == version.steps[0].metadata


def test_get_versions_returns_versions_in_order(repository, procedure):
    version_two = create_version(procedure.id, version=2)
    version_one = create_version(procedure.id, version=1)

    repository.save_version(version_two)
    repository.save_version(version_one)

    retrieved = repository.get_versions(procedure.id)

    assert tuple(item.version for item in retrieved) == (1, 2)


def test_get_versions_empty_result(repository, procedure):
    assert repository.get_versions(procedure.id) == ()


def test_duplicate_version_number_raises(repository, procedure):
    first = create_version(procedure.id, version=1)
    second = create_version(procedure.id, version=1)

    repository.save_version(first)

    with pytest.raises(sqlite3.IntegrityError):
        repository.save_version(second)


def test_duplicate_version_id_raises(repository, procedure):
    version = create_version(procedure.id)

    repository.save_version(version)

    duplicate = ProcedureVersion(
        id=version.id,
        procedure_id=procedure.id,
        version=2,
        steps=(ProcedureStep(instruction="Another step"),),
    )

    with pytest.raises(sqlite3.IntegrityError):
        repository.save_version(duplicate)

def test_cannot_save_version_for_missing_procedure(repository):
    version = create_version("missing-procedure")

    with pytest.raises(
        ValueError,
        match="Procedure not found",
    ):
        repository.save_version(version)


def test_update_procedure(repository, procedure):
    from dataclasses import replace

    updated = replace(procedure, current_version=2)

    repository.update(updated)

    retrieved = repository.get(procedure.id)

    assert retrieved.current_version == 2


def test_update_version_status(repository, procedure):
    from dataclasses import replace

    version = create_version(procedure.id)
    repository.save_version(version)

    validated = replace(
        version,
        status=ProcedureVersionStatus.VALIDATED,
    )

    repository.update_version(validated)

    retrieved = repository.get_version(version.id)

    assert retrieved.status == ProcedureVersionStatus.VALIDATED


def test_update_missing_procedure_raises(repository):
    procedure = Procedure(
        id="missing-id",
        name="Research",
        description="Description",
    )

    with pytest.raises(ValueError, match="Procedure not found"):
        repository.update(procedure)


def test_update_missing_version_raises(repository):
    version = ProcedureVersion(
        id="missing-version",
        procedure_id="missing-procedure",
        version=1,
        steps=(ProcedureStep(instruction="Step"),),
    )

    with pytest.raises(ValueError, match="Procedure version not found"):
        repository.update_version(version)

def test_get_versions_by_status(repository, procedure):
    draft = create_version(
        procedure.id,
        version=1,
        status=ProcedureVersionStatus.DRAFT,
    )
    under_validation = create_version(
        procedure.id,
        version=2,
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )

    repository.save_version(draft)
    repository.save_version(under_validation)

    result = repository.get_versions_by_status(
        ProcedureVersionStatus.UNDER_VALIDATION
    )

    assert result == (under_validation,)


def test_get_versions_by_status_returns_empty(repository):
    result = repository.get_versions_by_status(
        ProcedureVersionStatus.UNDER_VALIDATION
    )

    assert result == ()


def test_get_versions_by_status_across_procedures(
    repository,
    procedure,
):
    second_procedure = Procedure(
        name="Planning procedure",
        description="A reusable planning strategy",
    )
    repository.save(second_procedure)

    version1 = create_version(
        procedure.id,
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )
    version2 = create_version(
        second_procedure.id,
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )

    repository.save_version(version1)
    repository.save_version(version2)

    result = repository.get_versions_by_status(
        ProcedureVersionStatus.UNDER_VALIDATION
    )

    assert len(result) == 2
    assert {version.id for version in result} == {
        version1.id,
        version2.id,
    }

def test_search_returns_validated_matching_versions(repository, procedure):
    version = create_version(
        procedure.id,
        status=ProcedureVersionStatus.VALIDATED,
    )
    repository.save_version(version)

    results = repository.search("research strategy", limit=5)

    assert len(results) == 1
    assert results[0].id == version.id
    assert results[0].status == ProcedureVersionStatus.VALIDATED


def test_search_excludes_unvalidated_versions(repository, procedure):
    draft = create_version(
        procedure.id,
        status=ProcedureVersionStatus.DRAFT,
    )
    under_validation = create_version(
        procedure.id,
        version=2,
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )
    deprecated = create_version(
        procedure.id,
        version=3,
        status=ProcedureVersionStatus.DEPRECATED,
    )
    validated = create_version(
        procedure.id,
        version=4,
        status=ProcedureVersionStatus.VALIDATED,
    )

    for version in (draft, under_validation, deprecated, validated):
        repository.save_version(version)

    results = repository.search("research", limit=10)

    assert tuple(version.id for version in results) == (validated.id,)


def test_search_includes_under_validation_when_requested(
    repository,
    procedure,
):
    version = create_version(
        procedure.id,
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )
    repository.save_version(version)

    results = repository.search(
        "research strategy",
        limit=5,
        statuses=(ProcedureVersionStatus.UNDER_VALIDATION,),
    )

    assert len(results) == 1
    assert results[0].id == version.id
    assert results[0].status == ProcedureVersionStatus.UNDER_VALIDATION


def test_search_supports_multiple_statuses(repository, procedure):
    validated = create_version(
        procedure.id,
        version=1,
        status=ProcedureVersionStatus.VALIDATED,
    )
    under_validation = create_version(
        procedure.id,
        version=2,
        status=ProcedureVersionStatus.UNDER_VALIDATION,
    )
    draft = create_version(
        procedure.id,
        version=3,
        status=ProcedureVersionStatus.DRAFT,
    )

    for version in (validated, under_validation, draft):
        repository.save_version(version)

    results = repository.search(
        "research strategy",
        limit=10,
        statuses=(
            ProcedureVersionStatus.VALIDATED,
            ProcedureVersionStatus.UNDER_VALIDATION,
        ),
    )

    assert {version.id for version in results} == {
        validated.id,
        under_validation.id,
    }


def test_search_returns_empty_for_empty_statuses(repository, procedure):
    version = create_version(
        procedure.id,
        status=ProcedureVersionStatus.VALIDATED,
    )
    repository.save_version(version)

    results = repository.search(
        "research",
        limit=5,
        statuses=(),
    )

    assert results == ()


def test_search_ranks_more_relevant_versions_first(repository):
    first_procedure = Procedure(
        name="Research procedure",
        description="Research strategy",
    )
    second_procedure = Procedure(
        name="Research procedure",
        description="Research strategy",
    )

    repository.save(first_procedure)
    repository.save(second_procedure)

    less_relevant = create_version(
        first_procedure.id,
        status=ProcedureVersionStatus.VALIDATED,
    )
    more_relevant = ProcedureVersion(
        procedure_id=second_procedure.id,
        version=1,
        status=ProcedureVersionStatus.VALIDATED,
        steps=(
            ProcedureStep(
                instruction="Research research research",
                expected_result="Research findings",
            ),
        ),
    )

    repository.save_version(less_relevant)
    repository.save_version(more_relevant)

    results = repository.search("research", limit=5)

    assert results[0].id == more_relevant.id


def test_search_respects_limit(repository):
    for index in range(3):
        procedure = Procedure(
            name=f"Research procedure {index}",
            description="Research strategy",
        )
        repository.save(procedure)

        repository.save_version(
            create_version(
                procedure.id,
                status=ProcedureVersionStatus.VALIDATED,
            )
        )

    results = repository.search("research", limit=2)

    assert len(results) == 2


def test_search_returns_empty_for_blank_query(repository):
    assert repository.search("   ", limit=5) == ()


def test_search_returns_empty_for_punctuation_only_query(repository):
    assert repository.search("!!! ???", limit=5) == ()


def test_search_returns_empty_when_no_matches(repository, procedure):
    version = create_version(
        procedure.id,
        status=ProcedureVersionStatus.VALIDATED,
    )
    repository.save_version(version)

    assert repository.search("unrelatedterm", limit=5) == ()


def test_search_rejects_invalid_limit(repository):
    with pytest.raises(ValueError, match="limit must be >= 1"):
        repository.search("research", limit=0)

def test_save_version_does_not_create_embedding(
    repository,
    procedure,
):
    version = create_version(
        procedure.id,
        status=ProcedureVersionStatus.VALIDATED,
    )

    repository.save_version(version)

    with repository.database.connect() as connection:
        row = connection.execute(
            """
            SELECT procedure_version_id
            FROM procedure_embeddings
            WHERE procedure_version_id = ?
            """,
            (version.id,),
        ).fetchone()

    assert row is None

def test_save_and_get_procedure_with_no_validated_version(repository):
    procedure = Procedure(
        name="Research procedure",
        description="A reusable research strategy",
        current_version=0,
    )

    repository.save(procedure)

    retrieved = repository.get(procedure.id)

    assert retrieved is not None
    assert retrieved.current_version == 0