
import pytest

from trodn_core.experience.models import Experience
from trodn_core.learning.models import (
    LearningCycle,
    LearningExperienceStatus,
)
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.experiences import (
    SQLiteExperienceRepository,
)
from trodn_core.storage.sqlite.learning_cycles import (
    SQLiteLearningCycleRepository,
)
from trodn_core.storage.sqlite.learning_cycle_experiences import (
    SQLiteLearningCycleExperienceRepository,
)


pytestmark = pytest.mark.sqlite


@pytest.fixture
def repositories(tmp_path):
    database = SQLiteDatabase(tmp_path / "trodn.db")

    return (
        database,
        SQLiteLearningCycleRepository(database),
        SQLiteExperienceRepository(database),
        SQLiteLearningCycleExperienceRepository(database),
    )


def create_cycle(cycle_repository):
    cycle = LearningCycle()
    cycle_repository.save(cycle)
    return cycle


def create_experience(experience_repository, experience_id):
    experience = Experience(
        id=experience_id,
        agent_id="agent-1",
        task="Test task",
    )
    experience_repository.save(experience)
    return experience


def test_record_experiences(repositories):
    _, cycle_repo, experience_repo, history_repo = repositories

    cycle = create_cycle(cycle_repo)
    create_experience(experience_repo, "exp-1")
    create_experience(experience_repo, "exp-2")

    history_repo.record(cycle.id, ("exp-1", "exp-2"))

    assert history_repo.get_processed_experience_ids() == ()


def test_recorded_experiences_default_to_discovered(repositories):
    database, cycle_repo, experience_repo, history_repo = repositories

    cycle = create_cycle(cycle_repo)
    create_experience(experience_repo, "exp-1")

    history_repo.record(cycle.id, ("exp-1",))

    with database.connect() as connection:
        row = connection.execute(
            """
            SELECT processing_status
            FROM learning_cycle_experiences
            WHERE learning_cycle_id = ? AND experience_id = ?
            """,
            (cycle.id, "exp-1"),
        ).fetchone()

    assert row["processing_status"] == "discovered"


def test_update_status_to_processed(repositories):
    _, cycle_repo, experience_repo, history_repo = repositories

    cycle = create_cycle(cycle_repo)
    create_experience(experience_repo, "exp-1")

    history_repo.record(cycle.id, ("exp-1",))
    history_repo.update_status(
        cycle.id,
        "exp-1",
        LearningExperienceStatus.PROCESSED,
    )

    assert history_repo.get_processed_experience_ids() == ("exp-1",)


def test_update_status_to_failed(repositories):
    _, cycle_repo, experience_repo, history_repo = repositories

    cycle = create_cycle(cycle_repo)
    create_experience(experience_repo, "exp-1")

    history_repo.record(cycle.id, ("exp-1",))
    history_repo.update_status(
        cycle.id,
        "exp-1",
        LearningExperienceStatus.FAILED,
    )

    assert history_repo.get_processed_experience_ids() == ()


def test_failed_experience_can_be_recorded_in_another_cycle(repositories):
    _, cycle_repo, experience_repo, history_repo = repositories

    first_cycle = create_cycle(cycle_repo)
    second_cycle = create_cycle(cycle_repo)
    create_experience(experience_repo, "exp-1")

    history_repo.record(first_cycle.id, ("exp-1",))
    history_repo.update_status(
        first_cycle.id,
        "exp-1",
        LearningExperienceStatus.FAILED,
    )

    history_repo.record(second_cycle.id, ("exp-1",))

    assert history_repo.get_processed_experience_ids() == ()


def test_record_is_idempotent_and_does_not_reset_processed_status(repositories):
    _, cycle_repo, experience_repo, history_repo = repositories

    cycle = create_cycle(cycle_repo)
    create_experience(experience_repo, "exp-1")

    history_repo.record(cycle.id, ("exp-1",))
    history_repo.update_status(
        cycle.id,
        "exp-1",
        LearningExperienceStatus.PROCESSED,
    )

    history_repo.record(cycle.id, ("exp-1",))

    assert history_repo.get_processed_experience_ids() == ("exp-1",)


def test_update_missing_record_raises_value_error(repositories):
    _, _, _, history_repo = repositories

    with pytest.raises(ValueError, match="not found"):
        history_repo.update_status(
            "missing-cycle",
            "missing-experience",
            LearningExperienceStatus.PROCESSED,
        )


def test_record_rejects_empty_cycle_id(repositories):
    _, _, _, history_repo = repositories

    with pytest.raises(ValueError, match="learning_cycle_id"):
        history_repo.record("", ("exp-1",))


def test_record_rejects_empty_experience_id(repositories):
    _, cycle_repo, _, history_repo = repositories

    cycle = create_cycle(cycle_repo)

    with pytest.raises(ValueError, match="experience_ids"):
        history_repo.record(cycle.id, ("",))

def test_update_status_rejects_invalid_status(repositories):
    _, _, _, history_repo = repositories

    with pytest.raises(ValueError, match="status"):
        history_repo.update_status(
            "cycle-1",
            "exp-1",
            "processed",
        )

@pytest.mark.parametrize(
    ("cycle_id", "experience_id"),
    [
        ("", "exp-1"),
        ("cycle-1", ""),
    ],
)
def test_update_status_rejects_empty_ids(
    repositories,
    cycle_id,
    experience_id,
):
    _, _, _, history_repo = repositories

    with pytest.raises(ValueError):
        history_repo.update_status(
            cycle_id,
            experience_id,
            LearningExperienceStatus.PROCESSED,
        )

def test_get_processed_experience_ids_returns_distinct_sorted_ids(
    repositories,
):
    _, cycle_repo, experience_repo, history_repo = repositories

    first_cycle = create_cycle(cycle_repo)
    second_cycle = create_cycle(cycle_repo)

    for experience_id in ("exp-3", "exp-1", "exp-2"):
        create_experience(experience_repo, experience_id)

    history_repo.record(first_cycle.id, ("exp-3", "exp-1"))
    history_repo.record(second_cycle.id, ("exp-1", "exp-2"))

    for cycle_id, experience_ids in (
        (first_cycle.id, ("exp-3", "exp-1")),
        (second_cycle.id, ("exp-1", "exp-2")),
    ):
        for experience_id in experience_ids:
            history_repo.update_status(
                cycle_id,
                experience_id,
                LearningExperienceStatus.PROCESSED,
            )

    assert history_repo.get_processed_experience_ids() == (
        "exp-1",
        "exp-2",
        "exp-3",
    )