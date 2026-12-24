"""Where the laser stood and looked when it took a scan."""

from dataclasses import dataclass

from nuuops_perception.model.validation import INT32_MAX, INT32_MIN, check_finite, check_int


@dataclass(frozen=True, slots=True)
class LaserPose:
    """Position of the laser, not the robot centre, in the map frame.

    heading_deg is counterclockwise from the map x axis. It has no range limit.

    Raises:
        TypeError: A field has the wrong type.
        ValueError: A position is out of range or the heading is not finite.
    """

    x_mm: int
    y_mm: int
    heading_deg: float

    def __post_init__(self) -> None:
        check_int("x_mm", self.x_mm, INT32_MIN, INT32_MAX)
        check_int("y_mm", self.y_mm, INT32_MIN, INT32_MAX)
        check_finite("heading_deg", self.heading_deg)
