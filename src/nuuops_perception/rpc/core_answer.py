"""Result of one call into the perception core."""

from dataclasses import dataclass

from nuuops_perception.model.target_observation import TargetObservation


@dataclass(frozen=True, slots=True)
class CoreAnswer:
    """The observation after the call, and the times of the event that asked for it.

    The inference thread makes it. The three points in time come from the clock of the call.
    """

    observation: TargetObservation
    receipt_ns: int
    started_ns: int
    ended_ns: int
    # Part of the core time that the person detector used. It is 0 without a detection.
    detection_ns: int

    @property
    def processing_ns(self) -> int:
        return self.ended_ns - self.started_ns
