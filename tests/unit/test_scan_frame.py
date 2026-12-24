"""Scan frames must stay trustworthy for tracking across sparse and irregular scans."""

from dataclasses import FrozenInstanceError
from itertools import pairwise

import pytest

from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.scan_frame import ScanFrame

INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1
INT64_MAX = 2**63 - 1


def make_frame(**overrides):
    fields = {
        "stream_id": 1,
        "sequence": 1,
        "elapsed_ns": 1,
        "points_mm": (),
        "laser_pose": LaserPose(0, 0, 0.0),
    }
    return ScanFrame(**(fields | overrides))


def test_sparse_scan_keeps_points():
    # Order and duplicates are observations. Gaps from missing returns are not filled.
    points = ((1500, -200), (-3000, 0), (1500, -200), (10, 4000))

    frame = make_frame(points_mm=points)

    assert frame.points_mm == points


def test_empty_scan_is_valid():
    assert make_frame(points_mm=()).points_mm == ()


def test_range_limits_are_valid():
    frame = make_frame(
        stream_id=0,
        sequence=INT64_MAX,
        elapsed_ns=INT64_MAX,
        points_mm=((INT32_MIN, INT32_MAX),),
    )

    assert frame.points_mm == ((INT32_MIN, INT32_MAX),)
    assert frame.sequence == INT64_MAX


def test_irregular_timing():
    # The publisher suppresses unchanged scans, so intervals and sequences have gaps.
    frames = [
        make_frame(sequence=0, elapsed_ns=0),
        make_frame(sequence=1, elapsed_ns=100_000_000),
        make_frame(sequence=2, elapsed_ns=2_600_000_000),
        make_frame(sequence=9, elapsed_ns=2_600_000_001),
    ]

    intervals = [later.elapsed_seconds_since(earlier) for earlier, later in pairwise(frames)]

    assert intervals == pytest.approx([0.1, 2.5, 1e-9])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"stream_id": 2, "sequence": 6, "elapsed_ns": 600}, "stream_id differs"),
        ({"sequence": 5, "elapsed_ns": 600}, "sequence must increase"),
        ({"sequence": 4, "elapsed_ns": 600}, "sequence must increase"),
        ({"sequence": 6, "elapsed_ns": 500}, "elapsed_ns must increase"),
        ({"sequence": 6, "elapsed_ns": 400}, "elapsed_ns must increase"),
    ],
)
def test_rejects_unrelated_or_old_scan(overrides, message):
    previous = make_frame(sequence=5, elapsed_ns=500)
    current = make_frame(**overrides)

    with pytest.raises(ValueError, match=message):
        current.elapsed_seconds_since(previous)


@pytest.mark.parametrize("field", ["stream_id", "sequence", "elapsed_ns"])
@pytest.mark.parametrize("value", [True, 1.0, "1", None])
def test_rejects_counter_type(field, value):
    with pytest.raises(TypeError, match=f"{field} must be an int"):
        make_frame(**{field: value})


@pytest.mark.parametrize("field", ["stream_id", "sequence", "elapsed_ns"])
@pytest.mark.parametrize("value", [-1, INT64_MAX + 1])
def test_rejects_counter_range(field, value):
    with pytest.raises(ValueError, match=f"{field} must be from"):
        make_frame(**{field: value})


@pytest.mark.parametrize(
    "points",
    [
        None,
        [(1, 2)],
        ([1, 2],),
        ((1, 2), None),
        ((True, 2),),
        ((1, False),),
        ((1.0, 2),),
        ((1, "2"),),
    ],
)
def test_rejects_point_type_or_mutable_input(points):
    with pytest.raises(TypeError, match="points_mm"):
        make_frame(points_mm=points)


@pytest.mark.parametrize(
    "points",
    [
        ((),),
        ((1,),),
        ((1, 2, 3),),
        ((INT32_MIN - 1, 0),),
        ((0, INT32_MAX + 1),),
        ((0, 0), (INT32_MAX + 1, 0)),
    ],
)
def test_rejects_malformed_or_far_point(points):
    with pytest.raises(ValueError, match="points_mm"):
        make_frame(points_mm=points)


def test_frame_is_immutable():
    frame = make_frame()

    with pytest.raises(FrozenInstanceError):
        frame.sequence = 2
    assert not hasattr(frame, "__dict__")


def test_keeps_laser_pose():
    pose = LaserPose(-1615, 836, 90.5)

    assert make_frame(laser_pose=pose).laser_pose == pose


@pytest.mark.parametrize("pose", [None, (0, 0, 0.0), {"x_mm": 0}])
def test_rejects_laser_pose_type(pose):
    with pytest.raises(TypeError, match="laser_pose must be a LaserPose"):
        make_frame(laser_pose=pose)
