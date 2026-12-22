"""Target models must not show or accept a target that the status does not support."""

import math
from dataclasses import FrozenInstanceError

import pytest

from nuuops_perception.model.acquisition_zone import AcquisitionZone
from nuuops_perception.model.position_source import PositionSource
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus

SHOWN = (TargetStatus.AWAITING_CONFIRMATION, TargetStatus.LOCKED)
HIDDEN = tuple(status for status in TargetStatus if status not in SHOWN)


def make_fields(status):
    fields = {
        "status": status,
        "stream_id": 1,
        "sequence": 2,
        "candidate_id": "candidate-1",
        "position_mm": (1000.0, -500.0),
        "position_source": PositionSource.MEASURED,
        "measurement_age_ns": 0,
    }
    if status is TargetStatus.LOCKED:
        fields["velocity_mm_s"] = (0.0, 250.0)
    return fields


@pytest.mark.parametrize(
    ("position_mm", "inside"),
    [
        ((100.0, 200.0), True),
        ((400.0, 600.0), True),
        ((400.0, 600.001), False),
        ((-500.0, 200.0), False),
    ],
)
def test_zone_includes_boundary(position_mm, inside):
    zone = AcquisitionZone((100.0, 200.0), 500.0)

    assert zone.contains(position_mm) is inside


@pytest.mark.parametrize(
    ("center_mm", "radius_mm", "error"),
    [
        ([0.0, 0.0], 1.0, TypeError),
        ((0.0,), 1.0, ValueError),
        ((True, 0.0), 1.0, TypeError),
        ((math.nan, 0.0), 1.0, ValueError),
        ((0.0, math.inf), 1.0, ValueError),
        ((0.0, 0.0), 0.0, ValueError),
        ((0.0, 0.0), -1.0, ValueError),
        ((0.0, 0.0), math.inf, ValueError),
        ((0.0, 0.0), math.nan, ValueError),
        ((0.0, 0.0), "1", TypeError),
    ],
)
def test_rejects_invalid_zone(center_mm, radius_mm, error):
    with pytest.raises(error):
        AcquisitionZone(center_mm, radius_mm)


def test_zone_rejects_nan_position():
    with pytest.raises(ValueError, match="position_mm"):
        AcquisitionZone((0.0, 0.0), 1.0).contains((math.nan, 0.0))


@pytest.mark.parametrize("status", SHOWN)
def test_shown_target(status):
    fields = make_fields(status)

    observation = TargetObservation(**fields)

    assert observation.position_mm == fields["position_mm"]
    assert observation.velocity_mm_s == fields.get("velocity_mm_s")


@pytest.mark.parametrize("status", HIDDEN)
def test_hidden_target_with_optional_source(status):
    assert TargetObservation(status).stream_id is None
    assert TargetObservation(status, stream_id=0, sequence=0).sequence == 0
    assert TargetObservation(status, stream_id=3).stream_id == 3


@pytest.mark.parametrize(
    ("status", "missing"),
    [(status, name) for status in SHOWN for name in make_fields(status) if name != "status"],
)
def test_shown_target_requires_field(status, missing):
    fields = make_fields(status)
    del fields[missing]

    with pytest.raises(ValueError, match=f"requires {missing}"):
        TargetObservation(**fields)


@pytest.mark.parametrize("status", HIDDEN)
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("candidate_id", "c"),
        ("position_mm", (0.0, 0.0)),
        ("velocity_mm_s", (0.0, 0.0)),
        ("position_source", PositionSource.MEASURED),
        ("measurement_age_ns", 0),
    ],
)
def test_hidden_target_forbids_field(status, name, value):
    with pytest.raises(ValueError, match=f"forbids {name}"):
        TargetObservation(status, **{name: value})


def test_candidate_forbids_velocity():
    fields = make_fields(TargetStatus.AWAITING_CONFIRMATION)

    with pytest.raises(ValueError, match="forbids velocity_mm_s"):
        TargetObservation(**fields, velocity_mm_s=(0.0, 0.0))


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("status", "LOCKED", TypeError),
        ("stream_id", True, TypeError),
        ("stream_id", -1, ValueError),
        ("sequence", 2**63, ValueError),
        ("candidate_id", 7, TypeError),
        ("candidate_id", "", ValueError),
        ("position_mm", [0.0, 0.0], TypeError),
        ("position_mm", (math.inf, 0.0), ValueError),
        ("velocity_mm_s", (0.0, math.nan), ValueError),
        ("position_source", "MEASURED", TypeError),
        ("measurement_age_ns", 0.0, TypeError),
        ("measurement_age_ns", -1, ValueError),
    ],
)
def test_rejects_invalid_value(name, value, error):
    fields = make_fields(TargetStatus.LOCKED) | {name: value}

    with pytest.raises(error, match=name):
        TargetObservation(**fields)


@pytest.mark.parametrize("status", SHOWN)
@pytest.mark.parametrize(
    ("source", "age_ns"), [(PositionSource.MEASURED, 1), (PositionSource.PREDICTED, 0)]
)
def test_source_agrees_with_age(status, source, age_ns):
    # A prediction with age 0 would look like a fresh measurement.
    fields = make_fields(status) | {"position_source": source, "measurement_age_ns": age_ns}

    with pytest.raises(ValueError, match="measurement_age_ns"):
        TargetObservation(**fields)


def test_models_are_immutable():
    with pytest.raises(FrozenInstanceError):
        TargetObservation(TargetStatus.IDLE).status = TargetStatus.LOCKED
    with pytest.raises(FrozenInstanceError):
        AcquisitionZone((0.0, 0.0), 1.0).radius_mm = 2.0
