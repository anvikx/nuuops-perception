"""Drops the detections that the static map explains, and joins two on one pair of legs."""

from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from nuuops_perception.model.person_candidate import PersonCandidate
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.port.person_detector import PersonDetector

# These limits come from an offline test with simulator scans, not from a real robot. The scans
# lie a median of 54 mm from the map points. With 200 mm the filter works to a pose error of
# about 100 mm.
OFF_MAP_DISTANCE_MM = 200.0
PERSON_RADIUS_MM = 350.0
# With half of the points as the limit, most persons within 300 mm of a wall were dropped.
MIN_OFF_MAP_SHARE = 0.1
# The simulator person has legs 110 mm wide with their centres 240 mm apart. Both legs together
# measured 316 to 345 mm in the scans, and the legs of two persons 571 mm or more. The two limits
# are not measured on real persons.
MAX_LEG_WIDTH_MM = 200.0
MAX_LEG_PAIR_WIDTH_MM = 450.0

# No map point farther than this from the person can be near one of its scan points.
_MAP_REACH_MM = PERSON_RADIUS_MM + OFF_MAP_DISTANCE_MM


class MapFilteredDetector:
    """Drops a person that the static map explains, and joins two detections of one person.

    A person is dropped when nearly all scan points around it lie on the map.

    A point counts only for the nearest person. Without this, the leg of a real person kept a
    false person on the wall beside it, and the target became ambiguous. The false
    person can still stay when a leg is nearer to it, or when the detector misses the real
    person. The score does not decide, because the detector often gives a wall the same score
    as a person.

    It can also drop a real person who stands close to a wall, more often when another person,
    real or false, takes some of the points. A second person who is dropped does not make the
    target ambiguous. The map and the laser pose must use the same frame.

    The network can put one detection beside each leg of one person. They become one person
    between the legs when each has only one leg of its own and the two legs are as close as those
    of one person:

        detection  leg  leg  detection            becomes            leg  person  leg

    Two persons who each show one leg, that close together, become one person too.
    """

    def __init__(self, detector: PersonDetector, map_points_mm: NDArray[np.float64]) -> None:
        self._detector = detector
        self._map_points_mm = map_points_mm

    def detect(self, frame: ScanFrame) -> tuple[PersonCandidate, ...]:
        """Return the persons that the map does not explain, in the order of the detector.

        A joined person takes the place of its first detection and the higher score.
        """
        candidates = self._detector.detect(frame)
        if not candidates:
            return ()

        scan_mm = np.array(frame.points_mm, dtype=np.float64).reshape(-1, 2)
        positions_mm = np.array([candidate.position_mm for candidate in candidates])
        gaps = scan_mm[:, np.newaxis] - positions_mm
        distances_mm = np.hypot(gaps[..., 0], gaps[..., 1])
        is_near = distances_mm <= PERSON_RADIUS_MM
        # The detector returns no two persons closer than MIN_DISTANCE_M of its suppressor. Thus a
        # person always keeps the points within half of that distance, and no other person can
        # take them.
        nearest_person = distances_mm.argmin(axis=1)

        kept = []
        kept_legs_mm = []
        for index, candidate in enumerate(candidates):
            near = is_near[:, index]
            own = near & (nearest_person == index)
            # A person with no point of its own is judged by all points near it.
            judged = own if own.any() else near
            is_off_map = self._are_off_map(candidate, scan_mm[judged])
            if len(is_off_map) and np.mean(is_off_map) < MIN_OFF_MAP_SHARE:
                continue

            kept.append(candidate)
            # Points that belong to another person say nothing about the legs of this one.
            kept_legs_mm.append(scan_mm[judged][is_off_map] if own.any() else np.empty((0, 2)))
        return _join_split_persons(kept, kept_legs_mm)

    def _are_off_map(
        self, candidate: PersonCandidate, near_scan_mm: NDArray[np.float64]
    ) -> NDArray[np.bool_]:
        map_from_person = self._map_points_mm - candidate.position_mm
        near_map = map_from_person[np.abs(map_from_person).max(axis=1) <= _MAP_REACH_MM]
        if not len(near_map):
            return np.ones(len(near_scan_mm), dtype=np.bool_)

        near_scan = near_scan_mm - candidate.position_mm
        gaps = near_scan[:, np.newaxis] - near_map
        map_distances_mm = np.hypot(gaps[..., 0], gaps[..., 1]).min(axis=1)
        is_off_map: NDArray[np.bool_] = map_distances_mm > OFF_MAP_DISTANCE_MM
        return is_off_map


def _join_split_persons(
    people: list[PersonCandidate], legs_mm: list[NDArray[np.float64]]
) -> tuple[PersonCandidate, ...]:
    """Join each two persons whose points, one leg each, are one pair of legs."""
    single_legs = [
        index
        for index, leg_mm in enumerate(legs_mm)
        if len(leg_mm) and _width_mm(leg_mm) <= MAX_LEG_WIDTH_MM
    ]
    joined: dict[int, PersonCandidate] = {}
    absorbed: set[int] = set()
    for first, second in combinations(single_legs, 2):
        if {first, second} & (absorbed | joined.keys()):
            continue

        if _width_mm(np.concatenate((legs_mm[first], legs_mm[second]))) > MAX_LEG_PAIR_WIDTH_MM:
            continue

        # The detections were up to 315 mm from the person in the measured case, and the middle
        # of the legs up to 52 mm.
        x_mm, y_mm = (legs_mm[first].mean(axis=0) + legs_mm[second].mean(axis=0)) / 2
        score = max(people[first].score, people[second].score)
        joined[first] = PersonCandidate((float(x_mm), float(y_mm)), score)
        absorbed.add(second)

    return tuple(
        joined.get(index, person) for index, person in enumerate(people) if index not in absorbed
    )


def _width_mm(points_mm: NDArray[np.float64]) -> float:
    """Return the largest distance between two of the points."""
    gaps = points_mm[:, np.newaxis] - points_mm
    return float(np.hypot(gaps[..., 0], gaps[..., 1]).max())
