"""Static surroundings of one parked place."""

from math import hypot

from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.parked_place import ParkedPlace
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.service.scan_background import ScanBackground

# These two limits are estimates. They are not measured on the LD-90. At 5 m, 0.5 degrees moves
# a point by 44 mm, so each limit is about one cell of the background.
MAX_POSITION_CHANGE_MM = 50.0
MAX_HEADING_CHANGE_DEG = 0.5

_FULL_TURN_DEG = 360.0


def _turn_deg(from_deg: float, to_deg: float) -> float:
    """Return the size of the smallest turn. A heading has no range limit."""
    # The remainder comes first, because the difference of two large headings can overflow.
    difference_deg = abs(to_deg % _FULL_TURN_DEG - from_deg % _FULL_TURN_DEG)
    return min(difference_deg, _FULL_TURN_DEG - difference_deg)


class PlaceBackground:
    """A background with the place and the laser pose where it is valid.

    pose is the pose of the first scan. Compare each later scan with it and not with the scan
    before, or a slow drift is not seen.
    """

    def __init__(self, place: ParkedPlace, pose: LaserPose, duration_ns: int) -> None:
        self._place = place
        self._pose = pose
        self._scans = ScanBackground(duration_ns)

    @property
    def place(self) -> ParkedPlace:
        return self._place

    def is_at(self, pose: LaserPose) -> bool:
        """Return whether a scan from this pose fits the background."""
        moved_mm = hypot(pose.x_mm - self._pose.x_mm, pose.y_mm - self._pose.y_mm)
        turned_deg = _turn_deg(self._pose.heading_deg, pose.heading_deg)
        return moved_mm <= MAX_POSITION_CHANGE_MM and turned_deg <= MAX_HEADING_CHANGE_DEG

    def extract_foreground(
        self, frame: ScanFrame, person_mm: tuple[float, float] | None
    ) -> ScanFrame | None:
        """Return the scan without background points, or None while the background is learned.

        The points near person_mm, where a person was last seen, are not learned and not removed.

        Raises:
            ValueError: The learned scans fill too many cells.
        """
        return self._scans.extract_foreground(frame, person_mm)
