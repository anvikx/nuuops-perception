"""Puts map points on the 541 beams of the laser that the network reads."""

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from nuuops_perception.detection.scan_cutter import MISSING_RANGE_M
from nuuops_perception.model.laser_pose import LaserPose

BEAM_COUNT = 541
BEAM_STEP_DEG = 0.5
FIRST_BEAM_DEG = -135.0

_MM_PER_M = 1000.0
_HALF_TURN_DEG = 180.0
_FULL_TURN_DEG = 360.0
# exp(j * 2 * pi * angle / step) has one turn for each beam step, so its mean angle is the
# phase of the points on the grid.
_PHASE_TURNS_PER_DEG = 2.0 * math.pi / BEAM_STEP_DEG
_POINT_AXES = 2
_POINT_COORDINATES = 2


class BeamGrid:
    """The scan of one laser, as ranges on a fixed grid of beams.

    The heading of the pose has whole degrees only, but the laser may stand between them. The
    grid takes its phase, less than half a beam step, from the points. With no point the
    phase is 0.
    """

    def __init__(
        self, pose: LaserPose, points_mm: Sequence[Sequence[int]] | NDArray[np.int64]
    ) -> None:
        points = np.asarray(points_mm, dtype=np.float64)
        # An empty list has no second axis, so it is the same scan as an empty (0, 2) array.
        if points.shape == (0,):
            points = points.reshape(0, _POINT_COORDINATES)
        if points.ndim != _POINT_AXES or points.shape[1] != _POINT_COORDINATES:
            msg = f"points_mm needs the shape (n, 2), got {points.shape}"
            raise ValueError(msg)

        self._pose = pose
        self._origin = np.array([pose.x_mm, pose.y_mm], dtype=np.float64)

        offsets = points - self._origin
        distances_mm = np.hypot(offsets[:, 0], offsets[:, 1])
        # A point at the laser has no direction.
        has_direction = distances_mm > 0.0
        offsets = offsets[has_direction]
        self._distances_mm = distances_mm[has_direction]
        self._angles_deg = np.degrees(np.arctan2(offsets[:, 1], offsets[:, 0])) - pose.heading_deg
        self._phase_deg = self._estimate_phase()

    @property
    def phase_deg(self) -> float:
        return self._phase_deg

    def _estimate_phase(self) -> float:
        if self._angles_deg.size == 0:
            return 0.0

        mean = np.exp(1j * _PHASE_TURNS_PER_DEG * self._angles_deg).mean()
        return float(np.angle(mean) / _PHASE_TURNS_PER_DEG)

    def angles_rad(self) -> NDArray[np.float64]:
        """Return the angle of each beam in the laser frame, counterclockwise from its x axis."""
        steps = np.arange(BEAM_COUNT, dtype=np.float64)
        return np.radians(FIRST_BEAM_DEG + BEAM_STEP_DEG * steps)

    def ranges_m(self) -> NDArray[np.float32]:
        """Return one range for each beam, nearest point first. A beam with no point is missing."""
        ranges = np.full(BEAM_COUNT, MISSING_RANGE_M, dtype=np.float32)
        # Wrap into [-180, 180) so that a point behind the laser is not a point on a beam.
        centred = self._angles_deg - self._phase_deg
        wrapped = (centred + _HALF_TURN_DEG) % _FULL_TURN_DEG - _HALF_TURN_DEG
        beams = np.rint((wrapped - FIRST_BEAM_DEG) / BEAM_STEP_DEG).astype(np.int64)
        # No limit on the distance to the beam centre: an error of the laser position of a few
        # mm puts most points off their beam centre, and a limit then drops most of the scan.
        on_grid = (beams >= 0) & (beams < BEAM_COUNT)

        np.minimum.at(
            ranges,
            beams[on_grid],
            (self._distances_mm[on_grid] / _MM_PER_M).astype(np.float32),
        )
        return ranges

    def to_map_mm(self, xy_m: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return laser frame points, in metres, as map frame points in mm."""
        heading = math.radians(self._pose.heading_deg + self._phase_deg)
        cosine, sine = math.cos(heading), math.sin(heading)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        points = np.asarray(xy_m, dtype=np.float64).reshape(-1, 2)
        map_points: NDArray[np.float64] = points @ rotation.T * _MM_PER_M + self._origin
        return map_points
