"""Ownership of the one call that each robot can have."""

import threading


class RobotSlots:
    """Gives each robot to one call at a time.

    A claim number identifies the owner. A call that lost its slot (its number is old)
    cannot release the slot of the call that came after it.
    """

    def __init__(self) -> None:
        # Calls open and close on different threads of the server.
        self._lock = threading.Lock()
        self._claim_by_robot: dict[str, int] = {}
        self._last_claim = 0

    def claim(self, robot_id: str) -> int | None:
        """Return a claim number, or None when another call owns the robot."""
        with self._lock:
            if robot_id in self._claim_by_robot:
                return None

            self._last_claim += 1
            self._claim_by_robot[robot_id] = self._last_claim
            return self._last_claim

    def release(self, robot_id: str, claim: int) -> bool:
        """Free the robot if this claim still owns it. Return False when it does not."""
        with self._lock:
            if self._claim_by_robot.get(robot_id) != claim:
                return False

            del self._claim_by_robot[robot_id]
            return True
