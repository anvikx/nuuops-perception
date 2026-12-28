"""Learned backgrounds that outlive one session."""

from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.parked_place import ParkedPlace
from nuuops_perception.service.place_background import PlaceBackground

MAX_ROBOTS = 16


class BackgroundMemory:
    """Keeps the last learned background of each robot, until the process ends.

    Not thread safe: only the thread that runs the sessions uses it. The client can select the
    robot names, so the memory holds MAX_ROBOTS at most. Then it drops the background that was
    kept least recently, and that robot learns again.
    """

    def __init__(self) -> None:
        self._backgrounds: dict[str, PlaceBackground] = {}

    def keep(self, background: PlaceBackground) -> None:
        """Replace the background of the robot. Give only one that has finished learning."""
        robot_id = background.place.robot_id
        # A dict keeps the order of insertion, so a robot that is kept again must move to the end.
        self._backgrounds.pop(robot_id, None)
        self._backgrounds[robot_id] = background
        if len(self._backgrounds) > MAX_ROBOTS:
            del self._backgrounds[next(iter(self._backgrounds))]

    def recall(self, place: ParkedPlace, pose: LaserPose) -> PlaceBackground | None:
        """Return the background if it is from this place and fits this pose."""
        background = self._backgrounds.get(place.robot_id)
        if background is None or background.place != place or not background.is_at(pose):
            return None
        return background
