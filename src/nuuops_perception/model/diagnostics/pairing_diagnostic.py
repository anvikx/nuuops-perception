"""One combination of two accepted legs."""

from dataclasses import dataclass

from nuuops_perception.model.diagnostics.pairing_verdict import PairingVerdict


@dataclass(frozen=True, slots=True)
class PairingDiagnostic:
    """Leg centres in map millimetres. midpoint_mm is the candidate, or None if not PAIRED."""

    first_mm: tuple[float, float]
    second_mm: tuple[float, float]
    spacing_mm: float
    verdict: PairingVerdict
    midpoint_mm: tuple[float, float] | None
