
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping

from trodn_core.experience.events import (
    PROCEDURE_APPLIED_EVENT_NAME,
    ExecutionEvent,
)
from trodn_core.experience.outcomes import (
    Outcome,
    OutcomeStatus,
)
from trodn_core.retrieval.selection import ReliabilityStats
from trodn_core.storage.repositories import (
    ExecutionEventRepository,
    OutcomeRepository,
)


def _latest_outcome(
    outcomes: Outcome | Iterable[Outcome] | None,
) -> Outcome | None:
    """Return the latest developer-provided outcome."""

    if outcomes is None:
        return None

    if isinstance(outcomes, Outcome):
        return outcomes

    values = tuple(outcomes)

    if not values:
        return None

    return max(
        values,
        key=lambda outcome: outcome.evaluated_at,
    )


def aggregate_reliability(
    procedure_version_ids: Collection[str],
    events: Iterable[ExecutionEvent],
    outcomes_by_experience: Mapping[
        str, Outcome | Iterable[Outcome]
    ],
    source_experience_ids: Mapping[
        str, Collection[str]
    ] | None = None,
) -> dict[str, ReliabilityStats]:
    """
    Aggregate developer-evaluated outcomes for procedure applications.

    An experience contributes to a version only when:
    - Exactly one distinct procedure version was applied.
    - The latest application event says the procedure was followed.
    - A usable developer outcome exists.
    - The experience is not the procedure's source experience.
    """

    requested_ids = set(procedure_version_ids)

    if not requested_ids:
        return {}

    source_experience_ids = source_experience_ids or {}

    applications: dict[
        str, dict[str, list[ExecutionEvent]]
    ] = defaultdict(lambda: defaultdict(list))

    for event in events:
        if event.name != PROCEDURE_APPLIED_EVENT_NAME:
            continue

        version_id = event.procedure_version_id

        if version_id is None:
            continue

        # Only candidate versions are included in the result.
        # Other versions are still retained for ambiguity detection.
        applications[event.experience_id][version_id].append(event)

    counts = {
        version_id: {
            "successes": 0,
            "failures": 0,
            "partial": 0,
            "excluded": 0,
        }
        for version_id in requested_ids
    }

    for experience_id, version_events in applications.items():
        applied_version_ids = set(version_events)

        # Only candidate versions contribute statistics, but all applied
        # versions participate in deciding whether attribution is ambiguous.
        candidate_versions = applied_version_ids & requested_ids

        if not candidate_versions:
            continue

        if len(applied_version_ids) != 1:
            for version_id in candidate_versions:
                counts[version_id]["excluded"] += 1
            continue

        version_id = next(iter(applied_version_ids))

        if experience_id in source_experience_ids.get(version_id, ()):
            counts[version_id]["excluded"] += 1
            continue

        application_events = version_events[version_id]

        latest_application = max(
            application_events,
            key=lambda event: (
                event.sequence_number,
                event.occurred_at,
            ),
        )

        if latest_application.procedure_followed is not True:
            counts[version_id]["excluded"] += 1
            continue

        outcome = _latest_outcome(
            outcomes_by_experience.get(experience_id)
        )

        if outcome is None:
            counts[version_id]["excluded"] += 1
            continue

        if outcome.status == OutcomeStatus.SUCCESS:
            counts[version_id]["successes"] += 1

        elif outcome.status == OutcomeStatus.FAILURE:
            counts[version_id]["failures"] += 1

        elif outcome.status == OutcomeStatus.PARTIAL_SUCCESS:
            counts[version_id]["partial"] += 1

        else:
            counts[version_id]["excluded"] += 1

    return {
        version_id: ReliabilityStats(
            successes=values["successes"],
            failures=values["failures"],
            partial=values["partial"],
            runs=(
                values["successes"]
                + values["failures"]
                + values["partial"]
            ),
            excluded=values["excluded"],
        )
        for version_id, values in counts.items()
    }


def get_reliability_stats(
    procedure_version_ids: Collection[str],
    event_repository: ExecutionEventRepository,
    outcome_repository: OutcomeRepository,
    source_experience_ids: Mapping[
        str, Collection[str]
    ] | None = None,
) -> dict[str, ReliabilityStats]:
    """
    Load and aggregate reliability for multiple procedure versions.

    Application events are fetched in a batch. All events for the
    resulting experiences are then loaded to detect applications
    of additional procedure versions.
    """

    requested_ids = tuple(dict.fromkeys(procedure_version_ids))

    if not requested_ids:
        return {}

    application_events = (
        event_repository.get_by_procedure_version_ids(requested_ids)
    )

    experience_ids = tuple(
        dict.fromkeys(
            event.experience_id for event in application_events
        )
    )

    if not experience_ids:
        return aggregate_reliability(
            requested_ids,
            (),
            {},
            source_experience_ids,
        )

    # Fetch every event in these experiences. This detects applications
    # of versions that were not in the candidate set.
    all_events = event_repository.get_by_experience_ids(
        experience_ids
    )

    outcomes_by_experience = {
        experience_id: outcome
        for experience_id in experience_ids
        if (
            outcome := outcome_repository.get_by_experience_id(
                experience_id
            )
        ) is not None
    }

    return aggregate_reliability(
        requested_ids,
        all_events,
        outcomes_by_experience,
        source_experience_ids,
    )
