"""Learned backgrounds that outlive one session."""

from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.parked_place import ParkedPlace
from nuuops_perception.service.place_background import PlaceBackground


class BackgroundMemory:
    """Keeps the last learned background of each robot, until the process ends.

    Not thread safe: only the thread that runs the sessions uses it. It holds one background
    for each robot, so the number of robots bounds its size.
    """

    def __init__(self) -> None:
        self._backgrounds: dict[str, PlaceBackground] = {}

    def keep(self, background: PlaceBackground) -> None:
        """Replace the background of the robot. Give only one that has finished learning."""
        self._backgrounds[background.place.robot_id] = background

    def recall(self, place: ParkedPlace, pose: LaserPose) -> PlaceBackground | None:
        """Return the background if it is from this place and fits this pose."""
        background = self._backgrounds.get(place.robot_id)
        if background is None or background.place != place or not background.is_at(pose):
            return None
        return background
