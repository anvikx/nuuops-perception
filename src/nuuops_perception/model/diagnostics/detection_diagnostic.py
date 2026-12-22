"""Intermediate results of person detection in one scan."""

from dataclasses import dataclass

from nuuops_perception.model.diagnostics.pairing_diagnostic import PairingDiagnostic
from nuuops_perception.model.diagnostics.segment_diagnostic import SegmentDiagnostic


@dataclass(frozen=True, slots=True)
class DetectionDiagnostic:
    """Segments in beam order, and leg pairings with the PAIRED ones first.

    The tuples are bounded. segment_count and pairing_count are the totals before the cut.
    Legs and PAIRED entries are kept in preference to rejected ones.
    """

    segments: tuple[SegmentDiagnostic, ...]
    segment_count: int
    pairings: tuple[PairingDiagnostic, ...]
    pairing_count: int
