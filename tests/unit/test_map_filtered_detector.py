"""The filter must drop persons that are only static map points, and no person in open space."""

import statistics
import time

import numpy as np
import pytest

from nuuops_perception.detection.map_filtered_detector import MapFilteredDetector
from nuuops_perception.model.person_candidate import PersonCandidate
from synthetic_room import make_frame

# A straight wall at x = 3000.
WALL_MM = np.array([(3000.0, float(y)) for y in range(-2000, 2001, 20)])
ON_WALL = PersonCandidate((3000.0, 0.0), 0.99)
IN_OPEN_SPACE = PersonCandidate((1500.0, 0.0), 0.95)
ALSO_IN_OPEN_SPACE = PersonCandidate((1500.0, 700.0), 0.91)

# The geometry of a follow in the simulator that ended AMBIGUOUS with one person in the room. Six
# of the 55 points near the wall detection were on the near leg of the target.
BESIDE_TARGET_ON_WALL_MM = (2813.0, 0.0)
TARGET_MM = (2428.0, 345.0)
WALL_POINTS = tuple((3000, 10 * index) for index in range(-24, 25))
NEAR_LEG_OF_TARGET = tuple((2577, 190 + 5 * index) for index in range(6))

# One person in open space with a detection beside each leg, as in a follow in the simulator that
# ended AMBIGUOUS at 700 mm.
LEFT_OF_PERSON = PersonCandidate((1500.0, -260.0), 0.93)
RIGHT_OF_PERSON = PersonCandidate((1500.0, 260.0), 0.99)

# The size of the simulator map.
MAP_POINT_COUNT = 16_371
SCAN_POINT_COUNT = 541
CANDIDATE_COUNT = 10
# A quarter of the 102 ms between two scans. It finds only a large slowdown, because the time
# depends on the computer: 6 to 8 ms were measured on a Mac and on the CI machine. The detector
# needs 76 to 97 ms on that Mac, so measure both on the computer that runs the server.
COARSE_LIMIT_MS = 25.0
TIMED_SCANS = 30


class FixedDetector:
    def __init__(self, *candidates):
        self._candidates = candidates
        self.frames = []

    def detect(self, frame):
        self.frames.append(frame)
        return self._candidates


def points_around(candidate, count):
    x, y = candidate.position_mm
    return tuple((round(x), round(y) + 10 * index) for index in range(count))


def leg(y_mm, width_mm=80):
    """Three scan points on one leg in open space, with y_mm in the middle."""
    return tuple((1500, y_mm + offset) for offset in (-width_mm // 2, 0, width_mm // 2))


def detect(candidates, points_mm, map_points_mm=WALL_MM):
    detector = MapFilteredDetector(FixedDetector(*candidates), map_points_mm)
    return detector.detect(make_frame(points_mm))


def test_person_on_a_wall_is_dropped():
    assert detect([ON_WALL], points_around(ON_WALL, 10)) == ()


def test_persons_in_open_space_are_kept_in_their_order():
    people = (ON_WALL, IN_OPEN_SPACE, ALSO_IN_OPEN_SPACE)
    points = sum((points_around(person, 10) for person in people), ())

    assert detect(people, points) == (IN_OPEN_SPACE, ALSO_IN_OPEN_SPACE)


@pytest.mark.parametrize(("off_map_count", "is_kept"), [(0, False), (1, True), (2, True)])
def test_a_tenth_of_the_points_off_the_map_keeps_the_person(off_map_count, is_kept):
    off_map = tuple((2750, 10 * index) for index in range(off_map_count))
    points = points_around(ON_WALL, 10 - off_map_count) + off_map

    assert bool(detect([ON_WALL], points)) is is_kept


@pytest.mark.parametrize(("x_mm", "is_kept"), [(2800, False), (2799, True)])
def test_point_is_off_the_map_beyond_200_mm(x_mm, is_kept):
    person = PersonCandidate((2800.0, 0.0), 0.95)

    assert bool(detect([person], ((x_mm, 0),))) is is_kept


@pytest.mark.parametrize(("distance_mm", "is_kept"), [(350, True), (351, False)])
def test_only_points_within_350_mm_count_for_a_person(distance_mm, is_kept):
    off_map = (3000 - distance_mm, 0)

    assert bool(detect([ON_WALL], (*points_around(ON_WALL, 5), off_map))) is is_kept


def test_wall_point_at_the_far_side_of_the_reach_still_counts():
    """The scan point is 350 mm from the person and the map point 200 mm behind it."""
    person = PersonCandidate((2450.0, 0.0), 0.95)

    assert detect([person], ((2800, 0),)) == ()


def test_person_with_no_scan_point_near_is_kept():
    """Nothing shows that the map explains this person."""
    assert detect([ON_WALL], ()) == (ON_WALL,)


@pytest.mark.parametrize(("target_score", "wall_score"), [(1.0, 0.92), (0.92, 1.0)])
def test_leg_of_another_person_does_not_keep_a_wall(target_score, wall_score):
    """The detector often gives a wall the same score as a person, so the score must not decide."""
    target = PersonCandidate(TARGET_MM, target_score)
    wall = PersonCandidate(BESIDE_TARGET_ON_WALL_MM, wall_score)

    assert detect([target, wall], WALL_POINTS + NEAR_LEG_OF_TARGET) == (target,)
    assert detect([wall, target], WALL_POINTS + NEAR_LEG_OF_TARGET) == (target,)


def test_leg_nearer_to_the_wall_detection_still_keeps_it():
    """A known limit: in a long step, a leg can be nearer to the false person than to its own."""
    target = PersonCandidate(TARGET_MM, 1.0)
    wall = PersonCandidate(BESIDE_TARGET_ON_WALL_MM, 0.92)
    far_leg = tuple((2650, 120 + 5 * index) for index in range(6))

    assert detect([target, wall], WALL_POINTS + far_leg) == (target, wall)


def test_two_persons_near_a_wall_are_each_kept_by_their_own_leg():
    """Each inner leg is within 350 mm of both persons, but counts only for its own.

    It has 10 points, as many as 100 mm of the wall. One point of each outer leg is visible,
    because two persons who show only the inner legs look like one person.
    """
    people = (PersonCandidate((2800.0, 0.0), 1.0), PersonCandidate((2800.0, 500.0), 0.92))
    wall = tuple((3000, 10 * index) for index in range(-20, 71))
    inner_legs = tuple((2700, y + 5 * index) for y in (165, 290) for index in range(10))
    outer_legs = ((2700, -120), (2700, 620))

    assert detect(people, wall + inner_legs + outer_legs) == people


def test_two_persons_who_show_only_the_inner_legs_become_one():
    """A known limit: the scan is the same as for one person with a detection beside each leg."""
    people = (PersonCandidate((1500.0, 0.0), 1.0), PersonCandidate((1500.0, 500.0), 0.92))

    assert detect(people, leg(190) + leg(310)) == (PersonCandidate((1500.0, 250.0), 1.0),)


def test_wall_with_all_its_points_nearer_to_another_is_dropped():
    """Without points of its own, all points near the detection decide."""
    beside = PersonCandidate((2990.0, 0.0), 0.95)

    assert detect([ON_WALL, beside], ((2990, 0), (2990, 10))) == ()


@pytest.mark.parametrize(
    "people", [(LEFT_OF_PERSON, RIGHT_OF_PERSON), (RIGHT_OF_PERSON, LEFT_OF_PERSON)]
)
def test_two_detections_on_one_pair_of_legs_are_one_person(people):
    """Two persons near the target end the follow with AMBIGUOUS, but here is only one."""
    assert detect(people, leg(-120) + leg(120)) == (PersonCandidate((1500.0, 0.0), 0.99),)


def test_wall_behind_a_split_person_does_not_hide_the_pair_of_legs():
    wall = tuple((1800, 50 * index) for index in range(-8, 9))
    map_mm = np.array(wall, dtype=float)

    joined = detect((LEFT_OF_PERSON, RIGHT_OF_PERSON), leg(-120) + leg(120) + wall, map_mm)

    assert joined == (PersonCandidate((1500.0, 0.0), 0.99),)


@pytest.mark.parametrize(("outer_width_mm", "count"), [(450, 1), (452, 2)])
def test_two_legs_farther_apart_than_one_person_are_two_persons(outer_width_mm, count):
    people = (LEFT_OF_PERSON, RIGHT_OF_PERSON)
    leg_mm = outer_width_mm // 2 - 40

    assert len(detect(people, leg(-leg_mm) + leg(leg_mm))) == count


@pytest.mark.parametrize(("width_mm", "count"), [(200, 1), (202, 2)])
def test_detection_with_more_than_one_leg_is_not_joined(width_mm, count):
    people = (LEFT_OF_PERSON, RIGHT_OF_PERSON)

    assert len(detect(people, leg(-110, width_mm) + leg(150))) == count


def test_person_partly_behind_another_is_still_a_second_person():
    """One leg of the second person is hidden. The first person shows both legs."""
    people = (PersonCandidate((1500.0, 0.0), 0.99), PersonCandidate((1500.0, 500.0), 0.92))

    assert detect(people, leg(-90) + leg(90) + leg(300)) == people


def test_detection_without_a_leg_of_its_own_is_not_joined():
    """Nothing shows that it is the other leg of the same person."""
    people = (LEFT_OF_PERSON, RIGHT_OF_PERSON)

    assert detect(people, leg(-120)) == people


def test_split_person_beside_a_second_person_leaves_two():
    second = PersonCandidate((1500.0, 900.0), 0.95)
    points = leg(-120) + leg(120) + leg(780) + leg(1020)

    assert detect((LEFT_OF_PERSON, second, RIGHT_OF_PERSON), points) == (
        PersonCandidate((1500.0, 0.0), 0.99),
        second,
    )


def test_detector_reads_the_unchanged_scan():
    inner = FixedDetector()
    frame = make_frame(points_around(ON_WALL, 5))

    assert MapFilteredDetector(inner, WALL_MM).detect(frame) == ()
    assert inner.frames == [frame]


def test_filter_has_no_large_slowdown():
    # All points lie near the persons, which gives the filter the most work.
    generator = np.random.default_rng(1)
    map_points = generator.uniform(-3000, 3000, (MAP_POINT_COUNT, 2))
    points = tuple(
        (int(x), int(y)) for x, y in generator.uniform(-3000, 3000, (SCAN_POINT_COUNT, 2))
    )
    people = [
        PersonCandidate((float(x), float(y)), 0.95)
        for x, y in generator.uniform(-2500, 2500, (CANDIDATE_COUNT, 2))
    ]
    detector = MapFilteredDetector(FixedDetector(*people), map_points)
    frame = make_frame(points)

    times_ms = []
    for _ in range(TIMED_SCANS):
        started_ns = time.perf_counter_ns()
        detector.detect(frame)
        times_ms.append((time.perf_counter_ns() - started_ns) / 1e6)

    assert statistics.median(times_ms) < COARSE_LIMIT_MS
