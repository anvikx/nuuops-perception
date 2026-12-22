"""Geometric leg pair detection for a parked robot."""

import numpy as np
import numpy.typing as npt

from nuuops_perception.model.diagnostics.detection_diagnostic import DetectionDiagnostic
from nuuops_perception.model.diagnostics.pairing_diagnostic import PairingDiagnostic
from nuuops_perception.model.diagnostics.pairing_verdict import PairingVerdict
from nuuops_perception.model.diagnostics.segment_diagnostic import SegmentDiagnostic
from nuuops_perception.model.diagnostics.segment_verdict import SegmentVerdict
from nuuops_perception.model.person_candidate import PersonCandidate
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.port.diagnostic_sink import DiagnosticSink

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
# Bound the diagnostics of one scan. Every leg of a scan within MAX_LEGS fits.
MAX_SEGMENT_DIAGNOSTICS = 512
MAX_PAIRING_DIAGNOSTICS = 256


def _split_segments(points_mm: tuple[tuple[int, int], ...]) -> list[npt.NDArray[np.float64]]:
    points = np.array(points_mm, dtype=np.float64).reshape(-1, 2)

    # A repeated point is not more evidence. Keep the first one, in beam order.
    _, first_indices = np.unique(points, axis=0, return_index=True)
    points = points[np.sort(first_indices)]

    steps = np.diff(points, axis=0)
    breaks = np.flatnonzero(np.hypot(steps[:, 0], steps[:, 1]) > MAX_POINT_GAP_MM) + 1
    return np.split(points, breaks)


def _check_leg(
    segment: npt.NDArray[np.float64],
) -> tuple[SegmentVerdict, float | None, float | None]:
    """Return the verdict with the width and depth in mm, as far as the checks computed them."""
    if len(segment) < MIN_LEG_POINTS:
        return SegmentVerdict.TOO_FEW_POINTS, None, None
    if len(segment) > MAX_LEG_POINTS:
        return SegmentVerdict.TOO_MANY_POINTS, None, None

    offsets = segment[:, np.newaxis, :] - segment[np.newaxis, :, :]
    distances = np.hypot(offsets[..., 0], offsets[..., 1])
    start, end = np.unravel_index(np.argmax(distances), distances.shape)
    width = float(distances[start, end])
    if width < MIN_LEG_WIDTH_MM:
        return SegmentVerdict.TOO_NARROW, width, None
    if width > MAX_LEG_WIDTH_MM:
        return SegmentVerdict.TOO_WIDE, width, None

    chord = segment[end] - segment[start]
    relative = segment - segment[start]
    cross = chord[0] * relative[:, 1] - chord[1] * relative[:, 0]
    depth = float(np.max(np.abs(cross))) / width
    return _check_depth(width, depth), width, depth


def _check_depth(width: float, depth: float) -> SegmentVerdict:
    if depth < max(MIN_LEG_DEPTH_MM, MIN_DEPTH_TO_WIDTH * width):
        return SegmentVerdict.TOO_FLAT
    if depth > MAX_DEPTH_TO_WIDTH * width:
        return SegmentVerdict.TOO_DEEP
    return SegmentVerdict.LEG


def _to_pair(point: npt.NDArray[np.float64]) -> tuple[float, float]:
    # Plain floats do not keep the scan arrays in memory.
    return float(point[0]), float(point[1])


def _describe_segments(
    segments: list[npt.NDArray[np.float64]],
    checks: list[tuple[SegmentVerdict, float | None, float | None]],
) -> tuple[SegmentDiagnostic, ...]:
    # The sort is stable, so the cut drops the last rejected segments first.
    legs_first = sorted(
        range(len(segments)), key=lambda index: checks[index][0] is not SegmentVerdict.LEG
    )
    described = []
    for index in sorted(legs_first[:MAX_SEGMENT_DIAGNOSTICS]):
        segment = segments[index]
        verdict, width_mm, depth_mm = checks[index]
        described.append(
            SegmentDiagnostic(
                start_mm=_to_pair(segment[0]),
                end_mm=_to_pair(segment[-1]),
                point_count=len(segment),
                verdict=verdict,
                width_mm=width_mm,
                depth_mm=depth_mm,
                center_mm=(
                    _to_pair(segment.mean(axis=0)) if verdict is SegmentVerdict.LEG else None
                ),
            )
        )
    return tuple(described)


def _describe_pairing(
    first: npt.NDArray[np.float64], second: npt.NDArray[np.float64], spacing_mm: float
) -> PairingDiagnostic:
    verdict = PairingVerdict.PAIRED
    if spacing_mm < MIN_LEG_SPACING_MM:
        verdict = PairingVerdict.TOO_CLOSE
    elif spacing_mm > MAX_LEG_SPACING_MM:
        verdict = PairingVerdict.TOO_FAR

    return PairingDiagnostic(
        first_mm=_to_pair(first),
        second_mm=_to_pair(second),
        spacing_mm=spacing_mm,
        verdict=verdict,
        midpoint_mm=_to_pair((first + second) / 2) if verdict is PairingVerdict.PAIRED else None,
    )


class LegPairDetector:
    """Find person candidates as pairs of leg-shaped point segments."""

    def __init__(self, diagnostics: DiagnosticSink | None = None) -> None:
        self._diagnostics = diagnostics

    def detect(self, frame: ScanFrame) -> tuple[PersonCandidate, ...]:
        """Return each plausible leg pair, sorted by the x then y of its midpoint.

        A leg can be part of more than one pair. All such pairs are returned, so the caller can
        see the ambiguity. A single leg, or two legs that merge into one segment, gives no
        candidate.

        Raises:
            ValueError: The scan has more than MAX_LEGS leg-shaped segments.
        """
        # An empty scan splits into one segment without points.
        segments = [segment for segment in _split_segments(frame.points_mm) if len(segment)]
        checks = [_check_leg(segment) for segment in segments]
        centres = [
            segment.mean(axis=0)
            for segment, (verdict, _, _) in zip(segments, checks, strict=True)
            if verdict is SegmentVerdict.LEG
        ]
        # An empty result would look like an empty room, so too much clutter is an error.
        if len(centres) > MAX_LEGS:
            if self._diagnostics is not None:
                self._diagnostics.record_detection(
                    lambda: DetectionDiagnostic(
                        segments=_describe_segments(segments, checks),
                        segment_count=len(segments),
                        pairings=(),
                        pairing_count=0,
                    )
                )
            msg = f"scan has {len(centres)} leg segments, the limit is {MAX_LEGS}"
            raise ValueError(msg)

        legs = np.array(centres, dtype=np.float64).reshape(-1, 2)
        left, right = np.triu_indices(len(legs), k=1)
        offsets = legs[left] - legs[right]
        spacing = np.hypot(offsets[:, 0], offsets[:, 1])
        paired = (spacing >= MIN_LEG_SPACING_MM) & (spacing <= MAX_LEG_SPACING_MM)
        if self._diagnostics is not None:
            self._diagnostics.record_detection(
                lambda: DetectionDiagnostic(
                    segments=_describe_segments(segments, checks),
                    segment_count=len(segments),
                    pairings=tuple(
                        _describe_pairing(
                            legs[left[index]], legs[right[index]], float(spacing[index])
                        )
                        for index in np.argsort(~paired, kind="stable")[:MAX_PAIRING_DIAGNOSTICS]
                    ),
                    pairing_count=len(paired),
                )
            )

        midpoints = (legs[left[paired]] + legs[right[paired]]) / 2

        candidates = [
            PersonCandidate(_to_pair(midpoint), (int(first), int(second)))
            for midpoint, first, second in zip(midpoints, left[paired], right[paired], strict=True)
        ]
        return tuple(sorted(candidates, key=lambda candidate: candidate.position_mm))
