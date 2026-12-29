"""Legs can keep a target only when they continue the legs that the detector confirmed."""

import numpy as np
import pytest

from nuuops_perception.service.leg_bridge import LegBridge

PERSON = (2000, 0)


def leg(x, y):
    return tuple(
        (x + dx, y + dy) for dx, dy in ((-40, 10), (-20, -8), (0, -12), (20, -8), (40, 10))
    )


BOTH_LEGS = leg(2000, -120) + leg(2000, 120)


def remembering(points, map_points=None):
    bridge = LegBridge(map_points)
    bridge.remember(points, PERSON)
    return bridge


def test_finds_the_person_between_moved_legs():
    found = remembering(BOTH_LEGS).find(leg(2100, -120) + leg(2100, 120), (2080, 0))

    assert found.position_mm == pytest.approx((2100, 0), abs=5)


def test_one_hidden_leg_is_enough():
    assert remembering(BOTH_LEGS).find(leg(2000, 120), PERSON) is not None


def test_finds_nothing_without_confirmed_legs():
    assert LegBridge().find(BOTH_LEGS, PERSON) is None


def test_does_not_jump_to_an_object_that_was_not_a_leg():
    bridge = remembering(leg(2000, -250))

    assert bridge.find(leg(2000, 250), PERSON) is None


def test_more_groups_than_two_legs_are_furniture():
    chair = tuple(p for x in (1850, 2150) for y in (-150, 150) for p in leg(x, y))

    assert remembering(BOTH_LEGS).find(chair, PERSON) is None


def test_a_long_wall_is_not_a_leg():
    wall = tuple((2000, y) for y in range(-400, 401, 20))

    assert remembering(BOTH_LEGS).find(wall, PERSON) is None


def test_points_on_the_map_are_not_legs():
    door_frame = np.array([[2000.0, -120.0], [2000.0, 120.0]])

    assert remembering(BOTH_LEGS).find(BOTH_LEGS, PERSON) is not None
    assert remembering(BOTH_LEGS, door_frame).find(BOTH_LEGS, PERSON) is None
