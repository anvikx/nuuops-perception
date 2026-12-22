"""Area in which a target can be acquired."""

import math
from dataclasses import dataclass

from nuuops_perception.model.validation import check_finite, check_finite_pair


@dataclass(frozen=True, slots=True)
class AcquisitionZone:
    """Circle in map millimetres. Java defines it."""

    center_mm: tuple[float, float]
    radius_mm: float

    def __post_init__(self) -> None:
        check_finite_pair("center_mm", self.center_mm)
        check_finite("radius_mm", self.radius_mm)
        if self.radius_mm <= 0:
            msg = f"radius_mm must be positive, got {self.radius_mm}"
            raise ValueError(msg)

    def contains(self, position_mm: tuple[float, float]) -> bool:
        """Include the boundary."""
        check_finite_pair("position_mm", position_mm)
        return math.dist(self.center_mm, position_mm) <= self.radius_mm
