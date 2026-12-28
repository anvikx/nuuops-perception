"""Client messages as values of the core. ClientEventChecker accepted the message first."""

import numpy as np
from numpy.typing import NDArray

from nuuops_perception.model.acquisition_zone import AcquisitionZone
from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.parked_place import ParkedPlace
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.wire.v1 import perception_pb2 as pb


def decode_zone(acquire: pb.AcquireTarget) -> AcquisitionZone:
    return AcquisitionZone(
        center_mm=(acquire.center.x_mm, acquire.center.y_mm),
        radius_mm=acquire.radius_mm,
    )


def decode_place(acquire: pb.AcquireTarget) -> ParkedPlace | None:
    """Return the parked place of a watch, or None when the call is no watch."""
    if not acquire.HasField("watch"):
        return None
    return ParkedPlace(acquire.robot_id, acquire.watch.parked_place_id)


def decode_map_mm(acquire: pb.AcquireTarget) -> NDArray[np.float64] | None:
    """Return the static map as rows of x and y, or None when the client sent no map."""
    if not acquire.HasField("static_map"):
        return None
    static_map = acquire.static_map
    return np.array((static_map.x_mm, static_map.y_mm), dtype=np.float64).T


def decode_scan(scan: pb.ScanFrame, stream_id: int) -> ScanFrame:
    """Give the scan the stream of its call. A frame on the wire does not repeat it."""
    return ScanFrame(
        stream_id=stream_id,
        sequence=scan.sequence,
        elapsed_ns=scan.elapsed_ns,
        points_mm=tuple((point.x_mm, point.y_mm) for point in scan.points),
        laser_pose=LaserPose(
            x_mm=scan.laser_pose.x_mm,
            y_mm=scan.laser_pose.y_mm,
            heading_deg=scan.laser_pose.heading_deg,
        ),
    )
