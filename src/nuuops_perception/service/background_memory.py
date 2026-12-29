"""Learned backgrounds and last seen persons that outlive one session."""

from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.parked_place import ParkedPlace
from nuuops_perception.service.place_background import PlaceBackground

MAX_ROBOTS = 16


class BackgroundMemory:
    """Keeps the last learned background and the last locked person of each robot.

    Both stay until the process ends or a new one replaces them. The person does not belong to
    a place, because the robot usually stops at a new place after it loses the person.

    Not thread safe: only the thread that runs the sessions uses it. The client can select the
    robot names, so the memory holds MAX_ROBOTS of each kind at most. Then it drops the one that
    was kept least recently.
    """

    def __init__(self) -> None:
        self._backgrounds: dict[str, PlaceBackground] = {}
        self._persons_mm: dict[str, tuple[float, float]] = {}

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

    def remember_person(self, robot_id: str, position_mm: tuple[float, float]) -> None:
        """Replace the last measured position of the person that the robot is locked on."""
        self._persons_mm.pop(robot_id, None)
        self._persons_mm[robot_id] = position_mm
        if len(self._persons_mm) > MAX_ROBOTS:
            del self._persons_mm[next(iter(self._persons_mm))]

    def last_person_mm(self, robot_id: str) -> tuple[float, float] | None:
        """Return the last remembered position, or None if this robot had no lock."""
        return self._persons_mm.get(robot_id)
