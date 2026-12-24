"""The pose says where the laser stands and looks, so a bad value must never become a pose."""

import math
from dataclasses import FrozenInstanceError

import pytest

from nuuops_perception.model.laser_pose import LaserPose

INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


def test_keeps_position_and_heading():
    pose = LaserPose(x_mm=-1615, y_mm=836, heading_deg=90.5)

    assert (pose.x_mm, pose.y_mm, pose.heading_deg) == (-1615, 836, 90.5)


def test_zero_pose_is_valid():
    assert LaserPose(0, 0, 0.0).heading_deg == 0.0


def test_limits_are_valid():
    assert LaserPose(INT32_MIN, INT32_MAX, -720.0).x_mm == INT32_MIN


def test_integer_heading_is_valid():
    assert LaserPose(0, 0, 90).heading_deg == 90


@pytest.mark.parametrize("field", ["x_mm", "y_mm"])
@pytest.mark.parametrize("value", [True, 1.0, "1", None])
def test_rejects_position_type(field, value):
    fields = {"x_mm": 0, "y_mm": 0, "heading_deg": 0.0} | {field: value}

    with pytest.raises(TypeError, match=f"{field} must be an int"):
        LaserPose(**fields)


@pytest.mark.parametrize("field", ["x_mm", "y_mm"])
@pytest.mark.parametrize("value", [INT32_MIN - 1, INT32_MAX + 1])
def test_rejects_position_range(field, value):
    fields = {"x_mm": 0, "y_mm": 0, "heading_deg": 0.0} | {field: value}

    with pytest.raises(ValueError, match=f"{field} must be from"):
        LaserPose(**fields)


@pytest.mark.parametrize("value", [True, "90", None])
def test_rejects_heading_type(value):
    with pytest.raises(TypeError, match="heading_deg must be a number"):
        LaserPose(0, 0, value)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_rejects_heading_that_is_not_finite(value):
    with pytest.raises(ValueError, match="heading_deg must be finite"):
        LaserPose(0, 0, value)


def test_pose_is_immutable():
    pose = LaserPose(0, 0, 0.0)

    with pytest.raises(FrozenInstanceError):
        pose.x_mm = 1
