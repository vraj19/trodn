
from datetime import datetime, timedelta, timezone

import pytest

from trodn_core.experience.events import (
    PROCEDURE_APPLIED_EVENT_NAME,
    EventType,
    ExecutionEvent,
)
from trodn_core.experience.outcomes import (
    Outcome,
    OutcomeStatus,
)
from trodn_core.retrieval.reliability import (
    aggregate_reliability,
)

pytestmark = pytest.mark.retrieval

def make_event(
    experience_id: str,
    version_id: str,
    *,
    followed: bool = True,
    sequence_number: int = 1,
) -> ExecutionEvent:
    return ExecutionEvent(
        experience_id=experience_id,
        agent_id="agent-1",
        sequence_number=sequence_number,
        event_type=EventType.OBSERVATION,
        name=PROCEDURE_APPLIED_EVENT_NAME,
        input={
            "procedure_version_id": version_id,
            "followed": followed,
        },
    )


def make_outcome(
    experience_id: str,
    status: OutcomeStatus,
    evaluated_at: datetime | None = None,
) -> Outcome:
    return Outcome(
        experience_id=experience_id,
        status=status,
        evaluated_at=evaluated_at or datetime.now(timezone.utc),
    )


def test_aggregates_success_failure_and_partial() -> None:
    events = (
        make_event("exp-1", "version-1"),
        make_event("exp-2", "version-1"),
        make_event("exp-3", "version-1"),
    )

    outcomes = {
        "exp-1": make_outcome("exp-1", OutcomeStatus.SUCCESS),
        "exp-2": make_outcome("exp-2", OutcomeStatus.FAILURE),
        "exp-3": make_outcome("exp-3", OutcomeStatus.PARTIAL_SUCCESS),
    }

    stats = aggregate_reliability(
        {"version-1"},
        events,
        outcomes,
    )["version-1"]

    assert stats.successes == 1
    assert stats.failures == 1
    assert stats.partial == 1
    assert stats.runs == 3
    assert stats.excluded == 0
    assert stats.success_rate == pytest.approx(1 / 3)


def test_counts_version_once_per_experience() -> None:
    events = (
        make_event("exp-1", "version-1", sequence_number=1),
        make_event("exp-1", "version-1", sequence_number=2),
    )

    outcomes = {
        "exp-1": make_outcome("exp-1", OutcomeStatus.SUCCESS),
    }

    stats = aggregate_reliability(
        {"version-1"},
        events,
        outcomes,
    )["version-1"]

    assert stats.successes == 1
    assert stats.runs == 1


def test_excludes_experience_with_multiple_versions() -> None:
    events = (
        make_event("exp-1", "version-1"),
        make_event("exp-1", "version-2"),
    )

    outcomes = {
        "exp-1": make_outcome("exp-1", OutcomeStatus.SUCCESS),
    }

    stats = aggregate_reliability(
        {"version-1", "version-2"},
        events,
        outcomes,
    )

    assert stats["version-1"].runs == 0
    assert stats["version-1"].excluded == 1
    assert stats["version-2"].runs == 0
    assert stats["version-2"].excluded == 1


def test_excludes_non_candidate_version_when_detecting_ambiguity() -> None:
    events = (
        make_event("exp-1", "version-1"),
        make_event("exp-1", "version-outside-candidates"),
    )

    outcomes = {
        "exp-1": make_outcome("exp-1", OutcomeStatus.SUCCESS),
    }

    stats = aggregate_reliability(
        {"version-1"},
        events,
        outcomes,
    )["version-1"]

    assert stats.runs == 0
    assert stats.excluded == 1


def test_excludes_source_experience() -> None:
    events = (make_event("source-exp", "version-1"),)

    outcomes = {
        "source-exp": make_outcome(
            "source-exp",
            OutcomeStatus.SUCCESS,
        ),
    }

    stats = aggregate_reliability(
        {"version-1"},
        events,
        outcomes,
        source_experience_ids={
            "version-1": {"source-exp"},
        },
    )["version-1"]

    assert stats.runs == 0
    assert stats.excluded == 1


def test_excludes_unfollowed_application() -> None:
    events = (
        make_event("exp-1", "version-1", followed=False),
    )

    outcomes = {
        "exp-1": make_outcome("exp-1", OutcomeStatus.SUCCESS),
    }

    stats = aggregate_reliability(
        {"version-1"},
        events,
        outcomes,
    )["version-1"]

    assert stats.runs == 0
    assert stats.excluded == 1


def test_uses_latest_application_event_followed_flag() -> None:
    events = (
        make_event("exp-1", "version-1", followed=True, sequence_number=1),
        make_event("exp-1", "version-1", followed=False, sequence_number=2),
    )

    outcomes = {
        "exp-1": make_outcome("exp-1", OutcomeStatus.SUCCESS),
    }

    stats = aggregate_reliability(
        {"version-1"},
        events,
        outcomes,
    )["version-1"]

    assert stats.runs == 0
    assert stats.excluded == 1


def test_excludes_missing_outcome() -> None:
    stats = aggregate_reliability(
        {"version-1"},
        (make_event("exp-1", "version-1"),),
        {},
    )["version-1"]

    assert stats.runs == 0
    assert stats.excluded == 1


@pytest.mark.parametrize(
    "status",
    [
        OutcomeStatus.CANCELLED,
        OutcomeStatus.UNKNOWN,
    ],
)
def test_excludes_non_evaluable_outcomes(status) -> None:
    events = (make_event("exp-1", "version-1"),)
    outcomes = {
        "exp-1": make_outcome("exp-1", status),
    }

    stats = aggregate_reliability(
        {"version-1"},
        events,
        outcomes,
    )["version-1"]

    assert stats.runs == 0
    assert stats.excluded == 1


def test_uses_latest_outcome() -> None:
    now = datetime.now(timezone.utc)

    events = (make_event("exp-1", "version-1"),)

    outcomes = {
        "exp-1": (
            make_outcome(
                "exp-1",
                OutcomeStatus.FAILURE,
                now,
            ),
            make_outcome(
                "exp-1",
                OutcomeStatus.SUCCESS,
                now + timedelta(seconds=1),
            ),
        )
    }

    stats = aggregate_reliability(
        {"version-1"},
        events,
        outcomes,
    )["version-1"]

    assert stats.successes == 1
    assert stats.failures == 0


def test_returns_zero_stats_for_candidate_without_applications() -> None:
    stats = aggregate_reliability(
        {"version-1"},
        (),
        {},
    )

    assert stats["version-1"].runs == 0
    assert stats["version-1"].excluded == 0
