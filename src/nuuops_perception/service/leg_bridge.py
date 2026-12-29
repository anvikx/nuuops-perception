"""Finds the legs of a followed person in the scan when the detector misses the person."""

from collections.abc import Iterable
from math import dist

import numpy as np
from numpy.typing import NDArray

from nuuops_perception.model.person_candidate import PersonCandidate

Point = tuple[float, float]

# All limits are estimates. They are not measured on real persons.
# Points of one leg are closer than this. Two legs side by side can become one group.
MAX_POINT_GAP_MM = 100.0
MAX_GROUP_WIDTH_MM = 450.0
MIN_GROUP_POINTS = 3
MAX_LEG_GROUPS = 2
# From the expected position of the person to the middle of a group.
MAX_LEG_DISTANCE_MM = 300.0
# At 10 scans a second, a leg that swings at 3 m/s moves this far between two scans.
MAX_LEG_STEP_MM = 300.0
# A point this near to the static map is a wall, not a leg. The wall filter uses the same limit.
ON_MAP_DISTANCE_MM = 200.0

_REACH_MM = MAX_LEG_DISTANCE_MM + MAX_GROUP_WIDTH_MM / 2


class LegBridge:
    """Remembers the legs of the last scan and finds them again in the next one.

    It cannot tell a leg from a chair leg. So it accepts only groups that continue the legs of
    the scan before, and finds nothing when more groups than two legs are near the person.
    The caller limits the time without the detector.

    Without map_points_mm a wall that the caller did not remove can look like a leg.
    """

    def __init__(self, map_points_mm: NDArray[np.float64] | None = None) -> None:
        self._map_points_mm = map_points_mm
        self._legs_mm: tuple[Point, ...] = ()

    def remember(self, points_mm: Iterable[Point], person_mm: Point) -> None:
        """Keep the legs of a person that the detector found at person_mm."""
        self._legs_mm = self._find_groups(points_mm, person_mm)

    def find(self, points_mm: Iterable[Point], expected_mm: Point) -> PersonCandidate | None:
        """Return the person between the legs near expected_mm, or None.

        The legs are kept for the next scan only when a person is returned.
        """
        legs_mm = tuple(
            leg_mm
            for leg_mm in self._find_groups(points_mm, expected_mm)
            if any(dist(leg_mm, last_mm) <= MAX_LEG_STEP_MM for last_mm in self._legs_mm)
        )
        if not legs_mm:
            return None

        self._legs_mm = legs_mm
        # The score of a detector does not exist here.
        return PersonCandidate(_middle(legs_mm), score=0.0)

    def _find_groups(self, points_mm: Iterable[Point], person_mm: Point) -> tuple[Point, ...]:
        """Return the middle of each leg group near the person, or nothing if too many."""
        near = [point_mm for point_mm in points_mm if dist(point_mm, person_mm) <= _REACH_MM]
        middles = [
            _middle(group)
            for group in _split_groups(self._drop_map_points(near, person_mm))
            if len(group) >= MIN_GROUP_POINTS and _width(group) <= MAX_GROUP_WIDTH_MM
        ]
        legs_mm = tuple(
            middle for middle in middles if dist(middle, person_mm) <= MAX_LEG_DISTANCE_MM
        )
        return legs_mm if len(legs_mm) <= MAX_LEG_GROUPS else ()

    def _drop_map_points(self, points_mm: list[Point], person_mm: Point) -> list[Point]:
        if self._map_points_mm is None:
            return points_mm

        # A map can have 200,000 points, so compare each scan point only with the near ones.
        from_person = np.abs(self._map_points_mm - person_mm).max(axis=1)
        near_map_mm = self._map_points_mm[from_person <= _REACH_MM + ON_MAP_DISTANCE_MM]
        return [
            point_mm
            for point_mm in points_mm
            if not (np.hypot(*(near_map_mm - point_mm).T) <= ON_MAP_DISTANCE_MM).any()
        ]


def _split_groups(points_mm: list[Point]) -> list[list[Point]]:
    waiting = list(points_mm)
    groups = []
    while waiting:
        group = [waiting.pop()]
        # The list grows while it is read, so each new point also collects its neighbours.
        for member in group:
            group.extend(point for point in waiting if dist(point, member) <= MAX_POINT_GAP_MM)
            waiting = [point for point in waiting if dist(point, member) > MAX_POINT_GAP_MM]
        groups.append(group)
    return groups


def _middle(points_mm: Iterable[Point]) -> Point:
    xs, ys = zip(*points_mm, strict=True)
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _width(points_mm: list[Point]) -> float:
    return max(dist(first, second) for first in points_mm for second in points_mm)
