"""One cluster of neighbouring scan points."""

from dataclasses import dataclass

from nuuops_perception.model.diagnostics.segment_verdict import SegmentVerdict


@dataclass(frozen=True, slots=True)
class SegmentDiagnostic:
    """Segment boundaries in map millimetres and the result of the leg checks.

    start_mm and end_mm are the first and last point in beam order. Repeated points are not
    counted. width_mm and depth_mm are None when an earlier check failed. Only a leg has
    center_mm.
    """

    start_mm: tuple[float, float]
    end_mm: tuple[float, float]
    point_count: int
    verdict: SegmentVerdict
    width_mm: float | None
    depth_mm: float | None
    center_mm: tuple[float, float] | None
