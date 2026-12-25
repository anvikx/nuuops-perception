"""Drops the detections that the static map explains."""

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

# No map point farther than this from the person can be near one of its scan points.
_MAP_REACH_MM = PERSON_RADIUS_MM + OFF_MAP_DISTANCE_MM


class MapFilteredDetector:
    """Drops a person when nearly all scan points around it lie on the static map.

    A point counts only for the nearest person. Without this, the leg of a real person kept a
    false person on the wall beside it, and the target became ambiguous. The false
    person can still stay when a leg is nearer to it, or when the detector misses the real
    person. The score does not decide, because the detector often gives a wall the same score
    as a person.

    It can also drop a real person who stands close to a wall, more often when another person,
    real or false, takes some of the points. A second person who is dropped does not make the
    target ambiguous. The map and the laser pose must use the same frame.
    """

    def __init__(self, detector: PersonDetector, map_points_mm: NDArray[np.float64]) -> None:
        self._detector = detector
        self._map_points_mm = map_points_mm

    def detect(self, frame: ScanFrame) -> tuple[PersonCandidate, ...]:
        """Return the persons of the detector that the map does not explain, in their order."""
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
        for index, candidate in enumerate(candidates):
            near = is_near[:, index]
            own = near & (nearest_person == index)
            # A person with no point of its own is judged by all points near it.
            judged = own if own.any() else near
            if not self._is_on_map(candidate, scan_mm[judged]):
                kept.append(candidate)
        return tuple(kept)

    def _is_on_map(self, candidate: PersonCandidate, near_scan_mm: NDArray[np.float64]) -> bool:
        if not len(near_scan_mm):
            return False

        map_from_person = self._map_points_mm - candidate.position_mm
        near_map = map_from_person[np.abs(map_from_person).max(axis=1) <= _MAP_REACH_MM]
        if not len(near_map):
            return False

        near_scan = near_scan_mm - candidate.position_mm
        gaps = near_scan[:, np.newaxis] - near_map
        map_distances_mm = np.hypot(gaps[..., 0], gaps[..., 1]).min(axis=1)
        off_map_share = np.mean(map_distances_mm > OFF_MAP_DISTANCE_MM)
        return bool(off_map_share < MIN_OFF_MAP_SHARE)
