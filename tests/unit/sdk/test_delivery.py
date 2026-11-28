
from unittest.mock import Mock

import pytest

from trodn.delivery import Delivery, DeliveryStatus
from trodn_core.experience.events import EventType

pytestmark = pytest.mark.sdk


@pytest.fixture
def experience():
    return Mock()


@pytest.fixture
def delivery(experience):
    return Delivery(
        experience,
        procedure_id="procedure-1",
        procedure_version_id="version-1",
    )


def test_delivery_creates_unique_id(delivery):
    another = Delivery(
        Mock(),
        procedure_id="procedure-1",
        procedure_version_id="version-1",
    )

    assert delivery.id
    assert delivery.id != another.id


def test_delivery_starts_in_delivered_state(delivery):
    assert delivery.status == DeliveryStatus.DELIVERED


def test_delivery_records_delivery_event(experience, delivery):
    experience.record_event.assert_called_once_with(
        "procedure_delivered",
        event_type=EventType.OBSERVATION,
        input={
            "delivery_id": delivery.id,
            "procedure_id": "procedure-1",
            "procedure_version_id": "version-1",
        },
    )


def test_mark_used_records_application(experience, delivery):
    delivery.mark_used()

    experience.record_event.assert_any_call(
        "procedure_applied",
        event_type=EventType.OBSERVATION,
        input={
            "delivery_id": delivery.id,
            "procedure_id": "procedure-1",
            "procedure_version_id": "version-1",
            "followed": True,
        },
    )

    assert delivery.status == DeliveryStatus.USED


def test_mark_withheld_records_distinct_event(experience, delivery):
    delivery.mark_withheld()

    experience.record_event.assert_any_call(
        "procedure_withheld",
        event_type=EventType.OBSERVATION,
        input={
            "delivery_id": delivery.id,
            "procedure_id": "procedure-1",
            "procedure_version_id": "version-1",
        },
    )

    assert delivery.status == DeliveryStatus.WITHHELD


def test_cannot_mark_used_twice(delivery, experience):
    delivery.mark_used()

    experience.record_event.reset_mock()

    with pytest.raises(RuntimeError, match="already been decided"):
        delivery.mark_used()

    experience.record_event.assert_not_called()


def test_cannot_mark_withheld_twice(delivery):
    delivery.mark_withheld()

    with pytest.raises(RuntimeError, match="already been decided"):
        delivery.mark_withheld()


def test_cannot_change_used_delivery_to_withheld(delivery):
    delivery.mark_used()

    with pytest.raises(RuntimeError, match="already been decided"):
        delivery.mark_withheld()


def test_cannot_change_withheld_delivery_to_used(delivery):
    delivery.mark_withheld()

    with pytest.raises(RuntimeError, match="already been decided"):
        delivery.mark_used()


@pytest.mark.parametrize(
    ("procedure_id", "version_id"),
    [
        ("", "version-1"),
        ("   ", "version-1"),
        ("procedure-1", ""),
        ("procedure-1", "   "),
    ],
)
def test_delivery_rejects_empty_identifiers(
    experience,
    procedure_id,
    version_id,
):
    with pytest.raises(ValueError):
        Delivery(
            experience,
            procedure_id=procedure_id,
            procedure_version_id=version_id,
        )

    experience.record_event.assert_not_called()


def test_mark_used_does_not_update_status_if_event_fails(
    experience,
    delivery,
):
    experience.record_event.side_effect = RuntimeError("Storage failed")

    with pytest.raises(RuntimeError, match="Storage failed"):
        delivery.mark_used()

    assert delivery.status == DeliveryStatus.DELIVERED