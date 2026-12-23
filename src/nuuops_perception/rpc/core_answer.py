"""Result of one call into the perception core."""

from dataclasses import dataclass

from nuuops_perception.model.target_observation import TargetObservation


@dataclass(frozen=True, slots=True)
class CoreAnswer:
    """The observation after the call, and the time that the core used for it."""

    observation: TargetObservation
    processing_ns: int
