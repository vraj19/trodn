
import sqlite3

import pytest

from trodn_core.experience.models import Experience
from trodn_core.learning.models import LearningCycle
from trodn_core.storage.sqlite.database import SQLiteDatabase
from trodn_core.storage.sqlite.experiences import (
    SQLiteExperienceRepository,
)
from trodn_core.storage.sqlite.learning_claims import (
    SQLiteLearningClaimRepository,
)
from trodn_core.storage.sqlite.learning_cycles import (
    SQLiteLearningCycleRepository,
)


pytestmark = pytest.mark.sqlite


@pytest.fixture
def repositories(tmp_path):
    database = SQLiteDatabase(tmp_path / "trodn.db")

    return {
        "claims": SQLiteLearningClaimRepository(database),
        "experiences": SQLiteExperienceRepository(database),
        "cycles": SQLiteLearningCycleRepository(database),
    }


def create_experience(experience_id):
    return Experience(
        id=experience_id,
        agent_id="agent-1",
        task=f"Task for {experience_id}",
    )


def create_cycle(cycle_id):
    return LearningCycle(id=cycle_id)


def test_claim_available_experiences(repositories):
    claims = repositories["claims"]

    repositories["experiences"].save(create_experience("exp-1"))
    repositories["experiences"].save(create_experience("exp-2"))

    cycle = create_cycle("cycle-1")
    repositories["cycles"].save(cycle)

    result = claims.claim(
        ("exp-1", "exp-2"),
        cycle.id,
    )

    assert result == ("exp-1", "exp-2")


def test_already_claimed_experience_is_not_claimed_again(
    repositories,
):
    claims = repositories["claims"]

    repositories["experiences"].save(create_experience("exp-1"))

    repositories["cycles"].save(create_cycle("cycle-1"))
    repositories["cycles"].save(create_cycle("cycle-2"))

    first = claims.claim(("exp-1",), "cycle-1")
    second = claims.claim(("exp-1",), "cycle-2")

    assert first == ("exp-1",)
    assert second == ()


def test_claim_returns_only_newly_claimed_ids(repositories):
    claims = repositories["claims"]

    repositories["experiences"].save(create_experience("exp-1"))
    repositories["experiences"].save(create_experience("exp-2"))

    repositories["cycles"].save(create_cycle("cycle-1"))
    repositories["cycles"].save(create_cycle("cycle-2"))

    claims.claim(("exp-1",), "cycle-1")

    result = claims.claim(
        ("exp-1", "exp-2"),
        "cycle-2",
    )

    assert result == ("exp-2",)


def test_claim_is_idempotent(repositories):
    claims = repositories["claims"]

    repositories["experiences"].save(create_experience("exp-1"))
    repositories["cycles"].save(create_cycle("cycle-1"))

    first = claims.claim(("exp-1",), "cycle-1")
    second = claims.claim(("exp-1",), "cycle-1")

    assert first == ("exp-1",)
    assert second == ()


def test_release_makes_experience_available_again(repositories):
    claims = repositories["claims"]

    repositories["experiences"].save(create_experience("exp-1"))

    repositories["cycles"].save(create_cycle("cycle-1"))
    repositories["cycles"].save(create_cycle("cycle-2"))

    claims.claim(("exp-1",), "cycle-1")
    claims.release("cycle-1")

    result = claims.claim(("exp-1",), "cycle-2")

    assert result == ("exp-1",)


def test_release_only_removes_claims_for_given_cycle(repositories):
    claims = repositories["claims"]

    repositories["experiences"].save(create_experience("exp-1"))
    repositories["experiences"].save(create_experience("exp-2"))

    repositories["cycles"].save(create_cycle("cycle-1"))
    repositories["cycles"].save(create_cycle("cycle-2"))

    claims.claim(("exp-1",), "cycle-1")
    claims.claim(("exp-2",), "cycle-2")

    claims.release("cycle-1")

    result = claims.claim(
        ("exp-1", "exp-2"),
        "cycle-1",
    )

    assert result == ("exp-1",)


def test_claims_remain_after_learning_cycle_completion(repositories):
    claims = repositories["claims"]

    repositories["experiences"].save(create_experience("exp-1"))

    cycle = create_cycle("cycle-1")
    repositories["cycles"].save(cycle)

    claims.claim(("exp-1",), cycle.id)

    from dataclasses import replace
    from trodn_core.learning.models import LearningCycleStatus

    completed = replace(
        cycle,
        status=LearningCycleStatus.COMPLETED,
        completed_at=cycle.started_at,
    )
    repositories["cycles"].update(completed)

    result = claims.claim(("exp-1",), "cycle-1")

    assert result == ()


def test_claim_missing_experience_raises_integrity_error(repositories):
    claims = repositories["claims"]

    repositories["cycles"].save(create_cycle("cycle-1"))

    with pytest.raises(sqlite3.IntegrityError):
        claims.claim(("missing-experience",), "cycle-1")


def test_claim_missing_cycle_raises_integrity_error(repositories):
    claims = repositories["claims"]

    repositories["experiences"].save(create_experience("exp-1"))

    with pytest.raises(sqlite3.IntegrityError):
        claims.claim(("exp-1",), "missing-cycle")
