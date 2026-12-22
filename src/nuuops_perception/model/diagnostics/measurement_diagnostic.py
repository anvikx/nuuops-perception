"""One candidate that the tracker compared with its prediction."""

from dataclasses import dataclass

from nuuops_perception.model.diagnostics.measurement_verdict import MeasurementVerdict


@dataclass(frozen=True, slots=True)
class MeasurementDiagnostic:
    """Candidate position and its distance from the predicted position, in millimetres.

    gate_distance is the Mahalanobis distance. It is None for OUTSIDE_GATE, because the
    tracking library does not return the value for a candidate that it drops.
    """

    position_mm: tuple[float, float]
    jump_mm: float
    gate_distance: float | None
    verdict: MeasurementVerdict
