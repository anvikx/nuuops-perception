"""Intermediate results of matching one scan to the target."""

from dataclasses import dataclass

from nuuops_perception.model.diagnostics.association_outcome import AssociationOutcome
from nuuops_perception.model.diagnostics.measurement_diagnostic import MeasurementDiagnostic


@dataclass(frozen=True, slots=True)
class AssociationDiagnostic:
    """Prediction, compared measurements and filtered state, in map mm and mm/s.

    The prediction is an estimate, never evidence of the target. The filtered values are None
    unless the outcome is MATCHED. measurements is bounded, with the PLAUSIBLE ones first.
    measurement_count is the total before the cut.
    """

    outcome: AssociationOutcome
    predicted_position_mm: tuple[float, float]
    predicted_velocity_mm_s: tuple[float, float]
    measurements: tuple[MeasurementDiagnostic, ...]
    measurement_count: int
    filtered_position_mm: tuple[float, float] | None
    filtered_velocity_mm_s: tuple[float, float] | None
