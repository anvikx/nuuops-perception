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
