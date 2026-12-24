"""One LiDAR scan observation."""

from dataclasses import dataclass

from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.validation import (
    COORDINATES_PER_POINT,
    INT32_MAX,
    INT32_MIN,
    check_int,
)

INT64_MAX = 2**63 - 1
NANOSECONDS_PER_SECOND = 1_000_000_000


def _check_points(points: object) -> None:
    # Exact tuple types keep the frame immutable. A tuple subclass can add mutable state.
    if type(points) is not tuple:
        msg = f"points_mm must be a tuple, not {type(points).__name__}"
        raise TypeError(msg)

    for index, point in enumerate(points):
        if type(point) is not tuple:
            msg = f"points_mm[{index}] must be a tuple, not {type(point).__name__}"
            raise TypeError(msg)
        if len(point) != COORDINATES_PER_POINT:
            msg = f"points_mm[{index}] must be an (x, y) pair, got {len(point)} values"
            raise ValueError(msg)
        for coordinate in point:
            check_int(f"points_mm[{index}] coordinate", coordinate, INT32_MIN, INT32_MAX)


@dataclass(frozen=True, slots=True)
class ScanFrame:
    """Map-frame points in millimetres, in beam order.

    Missing returns have no entry, so a point index is not a beam number.
    laser_pose is where the laser stood and looked when it took the scan.
    elapsed_ns is the monotonic time since the start of the stream.

    Raises:
        TypeError: A field, the pose or a point has the wrong type.
        ValueError: A number is out of range or a point is not a pair.
    """

    stream_id: int
    sequence: int
    elapsed_ns: int
    points_mm: tuple[tuple[int, int], ...]
    laser_pose: LaserPose

    def __post_init__(self) -> None:
        check_int("stream_id", self.stream_id, 0, INT64_MAX)
        check_int("sequence", self.sequence, 0, INT64_MAX)
        check_int("elapsed_ns", self.elapsed_ns, 0, INT64_MAX)
        _check_points(self.points_mm)
        if type(self.laser_pose) is not LaserPose:
            msg = f"laser_pose must be a LaserPose, not {type(self.laser_pose).__name__}"
            raise TypeError(msg)

    def elapsed_seconds_since(self, previous: "ScanFrame") -> float:
        """Return the time from an earlier scan of the same stream. Sequences can be skipped.

        Raises:
            ValueError: The streams differ, or sequence or elapsed_ns did not increase.
        """
        if self.stream_id != previous.stream_id:
            msg = f"stream_id differs: {previous.stream_id} then {self.stream_id}"
            raise ValueError(msg)
        if self.sequence <= previous.sequence:
            msg = f"sequence must increase: {previous.sequence} then {self.sequence}"
            raise ValueError(msg)
        if self.elapsed_ns <= previous.elapsed_ns:
            msg = f"elapsed_ns must increase: {previous.elapsed_ns} then {self.elapsed_ns}"
            raise ValueError(msg)

        return (self.elapsed_ns - previous.elapsed_ns) / NANOSECONDS_PER_SECOND
