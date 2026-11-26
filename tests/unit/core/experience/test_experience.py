
from datetime import datetime, timezone, timedelta

import pytest

from trodn_core.experience import Experience


pytestmark = pytest.mark.experience


def test_root_experience():
    experience = Experience(
        agent_id="coordinator",
        task="Prepare research report"
    )

    assert experience.is_root
    assert experience.root_experience_id == experience.id
    assert experience.parent_experience_id is None


def test_child_experience():
    root = Experience(
        agent_id="coordinator",
        task="Prepare research report"
    )

    child = Experience(
        agent_id="researcher",
        task="Gather sources",
        parent_experience_id=root.id,
        root_experience_id=root.id
    )

    assert not child.is_root
    assert child.parent_experience_id == root.id
    assert child.root_experience_id == root.id


def test_recursive_experience_hierarchy():
    root = Experience(agent_id="coordinator", task="Research")

    child = Experience(
        agent_id="researcher",
        task="Gather sources",
        parent_experience_id=root.id,
        root_experience_id=root.id
    )

    grandchild = Experience(
        agent_id="browser",
        task="Open source pages",
        parent_experience_id=child.id,
        root_experience_id=root.id
    )

    assert grandchild.parent_experience_id == child.id
    assert grandchild.root_experience_id == root.id


def test_experience_rejects_empty_agent_id():
    with pytest.raises(ValueError):
        Experience(agent_id="", task="Research")


def test_experience_rejects_empty_task():
    with pytest.raises(ValueError):
        Experience(agent_id="agent", task="")


def test_experience_cannot_be_its_own_parent():
    with pytest.raises(ValueError):
        Experience(
            id="exp-1",
            agent_id="agent",
            task="Research",
            parent_experience_id="exp-1"
        )


def test_completed_at_cannot_precede_started_at():
    start = datetime.now(timezone.utc)

    with pytest.raises(ValueError):
        Experience(
            agent_id="agent",
            task="Research",
            started_at=start,
            completed_at=start - timedelta(seconds=1)
        )
