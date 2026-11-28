
import pytest

from trodn_core.diagnosis.models import Diagnosis
from trodn_core.experience.models import Experience
from trodn_core.learning.discovery import ExperienceDiscovery
from trodn_core.learning.models import LearningCycle, LearningExperienceStatus
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.diagnoses import (
    SQLiteDiagnosisRepository,
)
from trodn_core.storage.sqlite.experiences import (
    SQLiteExperienceRepository,
)
from trodn_core.storage.sqlite.learning_claims import (
    SQLiteLearningClaimRepository,
)
from trodn_core.storage.sqlite.learning_cycles import (
    SQLiteLearningCycleRepository,
)
from trodn_core.storage.sqlite.learning_cycle_experiences import (
    SQLiteLearningCycleExperienceRepository,
)


pytestmark = pytest.mark.learning


@pytest.fixture
def setup(tmp_path):
    database = SQLiteDatabase(tmp_path / "trodn.db")

    experience_repository = SQLiteExperienceRepository(database)
    diagnosis_repository = SQLiteDiagnosisRepository(database)
    claim_repository = SQLiteLearningClaimRepository(database)
    cycle_repository = SQLiteLearningCycleRepository(database)
    history_repository = SQLiteLearningCycleExperienceRepository(database)

    return {
        "experiences": experience_repository,
        "diagnoses": diagnosis_repository,
        "claims": claim_repository,
        "cycles": cycle_repository,
        "discovery": ExperienceDiscovery(
            experience_repository,
            claim_repository,
        ),
        "history": history_repository,
    }


def create_experience(experience_id):
    return Experience(
        id=experience_id,
        agent_id="agent-1",
        task=f"Task {experience_id}",
    )


def create_diagnosis(experience_id):
    return Diagnosis(
        experience_id=experience_id,
        summary="Test diagnosis",
    )


def test_discover_returns_eligible_experiences(setup):
    experience = create_experience("exp-1")
    setup["experiences"].save(experience)
    setup["diagnoses"].save(create_diagnosis("exp-1"))
    setup["cycles"].save(LearningCycle(id="cycle-1"))

    result = setup["discovery"].discover("cycle-1")

    assert result.experiences == (experience,)
    assert result.experience_ids == ("exp-1",)


def test_discover_returns_empty_when_no_experiences_are_eligible(setup):
    result = setup["discovery"].discover("cycle-1")

    assert result.experiences == ()
    assert result.experience_ids == ()


def test_discover_includes_experiences_without_diagnoses(setup):
    experience = create_experience("exp-1")
    setup["experiences"].save(experience)
    setup["cycles"].save(LearningCycle(id="cycle-1"))

    result = setup["discovery"].discover("cycle-1")

    assert result.experience_ids == (experience.id,)
    assert setup["claims"].is_claimed(experience.id)


def test_discover_excludes_already_claimed_experiences(setup):
    experience = create_experience("exp-1")
    setup["experiences"].save(experience)
    setup["diagnoses"].save(create_diagnosis("exp-1"))

    setup["cycles"].save(LearningCycle(id="cycle-1"))
    setup["cycles"].save(LearningCycle(id="cycle-2"))

    setup["claims"].claim(("exp-1",), "cycle-1")

    result = setup["discovery"].discover("cycle-2")

    assert result.experiences == ()


def test_discover_claims_only_available_experiences(setup):
    first = create_experience("exp-1")
    second = create_experience("exp-2")

    for experience in (first, second):
        setup["experiences"].save(experience)
        setup["diagnoses"].save(
            create_diagnosis(experience.id)
        )

    setup["cycles"].save(LearningCycle(id="cycle-1"))
    setup["cycles"].save(LearningCycle(id="cycle-2"))

    setup["claims"].claim(("exp-1",), "cycle-1")

    result = setup["discovery"].discover("cycle-2")

    assert result.experience_ids == ("exp-2",)


def test_discover_rejects_empty_cycle_id(setup):
    with pytest.raises(
        ValueError,
        match="learning_cycle_id must be a non-empty string",
    ):
        setup["discovery"].discover("")


@pytest.mark.parametrize("cycle_id", [" ", "\t", "\n"])
def test_discover_rejects_whitespace_cycle_id(setup, cycle_id):
    with pytest.raises(
        ValueError,
        match="learning_cycle_id must be a non-empty string",
    ):
        setup["discovery"].discover(cycle_id)


@pytest.mark.parametrize("cycle_id", [None, 123, []])
def test_discover_rejects_non_string_cycle_id(setup, cycle_id):
    with pytest.raises(
        ValueError,
        match="learning_cycle_id must be a non-empty string",
    ):
        setup["discovery"].discover(cycle_id)


def test_discover_preserves_deterministic_order(setup):
    experiences = [
        create_experience("exp-3"),
        create_experience("exp-1"),
        create_experience("exp-2"),
    ]

    for experience in experiences:
        setup["experiences"].save(experience)
        setup["diagnoses"].save(
            create_diagnosis(experience.id)
        )

    setup["cycles"].save(LearningCycle(id="cycle-1"))

    result = setup["discovery"].discover("cycle-1")

    expected = tuple(
        sorted(
            experiences,
            key=lambda item: (item.started_at, item.id),
        )
    )

    assert result.experiences == expected


def test_discover_allows_previously_failed_experiences(setup):
    experience = create_experience("exp-retry")

    setup["experiences"].save(experience)
    setup["diagnoses"].save(create_diagnosis("exp-retry"))

    first_cycle = LearningCycle()
    setup["cycles"].save(first_cycle)

    setup["claims"].claim(
        ("exp-retry",),
        first_cycle.id,
    )
    setup["history"].record(
        first_cycle.id,
        ("exp-retry",),
    )

    setup["history"].update_status(
        first_cycle.id,
        "exp-retry",
        LearningExperienceStatus.FAILED,
    )

    setup["claims"].release(first_cycle.id)

    second_cycle = LearningCycle()
    setup["cycles"].save(second_cycle)

    result = setup["discovery"].discover(second_cycle.id)

    assert result.experience_ids == ("exp-retry",)


def test_discover_excludes_previously_processed_experiences(setup):
    experience = create_experience("exp-processed")

    setup["experiences"].save(experience)
    setup["diagnoses"].save(create_diagnosis("exp-processed"))

    first_cycle = LearningCycle()
    setup["cycles"].save(first_cycle)

    setup["claims"].claim(("exp-processed",), first_cycle.id)

    setup["history"].record(
        first_cycle.id,
        ("exp-processed",),
    )

    setup["history"].update_status(
        first_cycle.id,
        "exp-processed",
        LearningExperienceStatus.PROCESSED,
    )

    setup["claims"].release(first_cycle.id)

    second_cycle = LearningCycle()
    setup["cycles"].save(second_cycle)

    result = setup["discovery"].discover(second_cycle.id)

    assert result.experience_ids == ()


def test_discover_rejects_claimed_ids_not_in_candidates():
    class FakeExperienceRepository:
        def get_eligible_for_learning(self):
            return (create_experience("exp-1"),)

    class FakeClaimRepository:
        def claim(self, experience_ids, learning_cycle_id):
            return ("exp-1", "unexpected-exp")

    discovery = ExperienceDiscovery(
        FakeExperienceRepository(),
        FakeClaimRepository(),
    )

    with pytest.raises(
        ValueError,
        match="Claim repository returned unknown experience IDs",
    ):
        discovery.discover("cycle-1")
