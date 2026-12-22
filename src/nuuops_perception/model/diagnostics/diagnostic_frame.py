"""Explanation of one scan."""

from dataclasses import dataclass

from nuuops_perception.model.diagnostics.association_diagnostic import AssociationDiagnostic
from nuuops_perception.model.diagnostics.detection_diagnostic import DetectionDiagnostic
from nuuops_perception.model.diagnostics.scan_outcome import ScanOutcome
from nuuops_perception.model.target_observation import TargetObservation


@dataclass(frozen=True, slots=True)
class DiagnosticFrame:
    """Intermediate results of one scan. History only, never evidence of a current target.

    stream_id, sequence and elapsed_ns identify the source scan. The scan points are not kept.
    observation is the state after this scan, and can expire later.
    detection is None when detection did not run or did not finish. It does not run while the
    background is learned. During the later search it describes the scan without background.
    association is None when the scan was not compared with a prediction, for example at the
    first sighting of a candidate or when the acquisition zone has several.
    processing_ns includes the time to build the diagnostics. It is None when the timer failed.
    error describes the exception that ended the scan. record_error describes a failure of
    the diagnostics alone, which did not affect tracking.
    """

    stream_id: int
    sequence: int
    elapsed_ns: int
    age_ns: int
    point_count: int
    outcome: ScanOutcome
    observation: TargetObservation
    detection: DetectionDiagnostic | None
    association: AssociationDiagnostic | None
    processing_ns: int | None
    error: str | None
    record_error: str | None
