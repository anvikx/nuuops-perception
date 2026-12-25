"""Where a robot is parked for a watch."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParkedPlace:
    """One place of one robot. The client chooses the name of the place.

    Raises:
        ValueError: A name is empty.
    """

    robot_id: str
    place_id: str

    def __post_init__(self) -> None:
        if not self.robot_id or not self.place_id:
            msg = "robot_id and place_id must not be empty"
            raise ValueError(msg)
