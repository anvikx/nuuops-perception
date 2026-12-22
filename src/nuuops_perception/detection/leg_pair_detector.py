"""Geometric leg pair detection for a parked robot."""

import numpy as np
import numpy.typing as npt

from nuuops_perception.model.scan_frame import ScanFrame

# The thresholds are experimental. They are tuned on synthetic scans only, not on LD-90 data.
MAX_POINT_GAP_MM = 70.0
MIN_LEG_POINTS = 3
# Bounds the memory of the width calculation. A larger segment is not treated as a leg.
MAX_LEG_POINTS = 200
MIN_LEG_WIDTH_MM = 50.0
MAX_LEG_WIDTH_MM = 200.0
# Depth is the distance of a point from the line between the two ends of the leg.
# It separates a rounded leg from a flat surface of the same width.
MIN_LEG_DEPTH_MM = 10.0
MIN_DEPTH_TO_WIDTH = 0.12
MAX_DEPTH_TO_WIDTH = 0.75
MIN_LEG_SPACING_MM = 100.0
MAX_LEG_SPACING_MM = 500.0
# Bounds the memory and time of the pairing.
MAX_LEGS = 256


def _split_segments(points_mm: tuple[tuple[int, int], ...]) -> list[npt.NDArray[np.float64]]:
    points = np.array(points_mm, dtype=np.float64).reshape(-1, 2)

    # A repeated point is not more evidence. Keep the first one, in beam order.
    _, first_indices = np.unique(points, axis=0, return_index=True)
    points = points[np.sort(first_indices)]

    steps = np.diff(points, axis=0)
    breaks = np.flatnonzero(np.hypot(steps[:, 0], steps[:, 1]) > MAX_POINT_GAP_MM) + 1
    return np.split(points, breaks)


def _is_leg(segment: npt.NDArray[np.float64]) -> bool:
    if not MIN_LEG_POINTS <= len(segment) <= MAX_LEG_POINTS:
        return False

    offsets = segment[:, np.newaxis, :] - segment[np.newaxis, :, :]
    distances = np.hypot(offsets[..., 0], offsets[..., 1])
    start, end = np.unravel_index(np.argmax(distances), distances.shape)
    width = float(distances[start, end])
    if not MIN_LEG_WIDTH_MM <= width <= MAX_LEG_WIDTH_MM:
        return False

    chord = segment[end] - segment[start]
    relative = segment - segment[start]
    cross = chord[0] * relative[:, 1] - chord[1] * relative[:, 0]
    depth = float(np.max(np.abs(cross))) / width
    min_depth = max(MIN_LEG_DEPTH_MM, MIN_DEPTH_TO_WIDTH * width)
    return min_depth <= depth <= MAX_DEPTH_TO_WIDTH * width


class LegPairDetector:
    """Find person candidates as pairs of leg-shaped point segments."""

    def detect(self, frame: ScanFrame) -> tuple[tuple[float, float], ...]:
        """Return the midpoint of each plausible leg pair in map millimetres, sorted by x then y.

        A leg can be part of more than one pair. All such pairs are returned, so the caller can
        see the ambiguity. A single leg, or two legs that merge into one segment, gives no
        candidate.

        Raises:
            ValueError: The scan has more than MAX_LEGS leg-shaped segments.
        """
        centres = [
            segment.mean(axis=0) for segment in _split_segments(frame.points_mm) if _is_leg(segment)
        ]
        # An empty result would look like an empty room, so too much clutter is an error.
        if len(centres) > MAX_LEGS:
            msg = f"scan has {len(centres)} leg segments, the limit is {MAX_LEGS}"
            raise ValueError(msg)

        legs = np.array(centres, dtype=np.float64).reshape(-1, 2)
        left, right = np.triu_indices(len(legs), k=1)
        offsets = legs[left] - legs[right]
        spacing = np.hypot(offsets[:, 0], offsets[:, 1])
        paired = (spacing >= MIN_LEG_SPACING_MM) & (spacing <= MAX_LEG_SPACING_MM)
        midpoints = (legs[left[paired]] + legs[right[paired]]) / 2

        return tuple(sorted((float(x), float(y)) for x, y in midpoints))
