"""The Java client keeps a copy of these bytes, so they are a cross-language contract."""

from pathlib import Path

import pytest

from nuuops_perception.wire.v1 import perception_pb2 as pb

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "wire" / "v1"
ABOVE_32_BITS_SEQUENCE = 5_000_000_000
ABOVE_32_BITS_ELAPSED_NS = 6_000_000_000
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


def build_acquire():
    return pb.ClientEvent(
        request_id=1,
        acquire=pb.AcquireTarget(
            center=pb.PositionMm(x_mm=-1200.5, y_mm=0.0),
            radius_mm=750.0,
            robot_id="nuusku",
            stream_id=3,
            stale_timeout_ns=500_000_000,
            miss_tolerance_ns=0,
        ),
    )


def build_scan():
    return pb.ClientEvent(
        request_id=7,
        scan=pb.ScanFrame(
            sequence=ABOVE_32_BITS_SEQUENCE,
            elapsed_ns=ABOVE_32_BITS_ELAPSED_NS,
            age_at_send_ns=0,
            points=[
                pb.ScanPointMm(x_mm=-1500, y_mm=250),
                pb.ScanPointMm(x_mm=0, y_mm=0),
                pb.ScanPointMm(x_mm=INT32_MAX, y_mm=INT32_MIN),
            ],
            laser_pose=pb.LaserPose(x_mm=-1615, y_mm=836, heading_deg=90.5),
        ),
    )


def build_empty_scan():
    return pb.ClientEvent(
        request_id=8,
        scan=pb.ScanFrame(
            sequence=0,
            elapsed_ns=0,
            age_at_send_ns=0,
            laser_pose=pb.LaserPose(x_mm=0, y_mm=0, heading_deg=0.0),
        ),
    )


def build_locked():
    return pb.ServerEvent(
        request_id=9,
        observation=pb.TargetObservation(
            status=pb.TARGET_STATUS_LOCKED,
            source_sequence=ABOVE_32_BITS_SEQUENCE,
            candidate_id="c-1",
            position=pb.PositionMm(x_mm=-10.25, y_mm=0.0),
            velocity=pb.VelocityMmS(x_mm_s=0.0, y_mm_s=-300.5),
            processing_ns=0,
            position_source=pb.POSITION_SOURCE_PREDICTED,
            measurement_age_ns=100_000_000,
        ),
    )


def build_expiry():
    return pb.ServerEvent(
        observation=pb.TargetObservation(
            status=pb.TARGET_STATUS_IDLE,
            policy_expiry=pb.POLICY_EXPIRY_ACQUISITION,
        ),
    )


def decode_and_compare(name, built):
    content = (FIXTURES / name).read_bytes()
    decoded = type(built).FromString(content)

    assert decoded == built
    assert built.SerializeToString(deterministic=True) == content
    return decoded


def test_acquire_keeps_explicit_zero():
    decoded = decode_and_compare("client_acquire.bin", build_acquire())

    assert decoded.acquire.HasField("miss_tolerance_ns")
    assert decoded.acquire.center.HasField("y_mm")


def test_scan_keeps_wide_counters_and_zero_point():
    decoded = decode_and_compare("client_scan.bin", build_scan())

    assert decoded.scan.HasField("age_at_send_ns")
    assert decoded.scan.points[1].HasField("x_mm")
    assert decoded.scan.points[1].HasField("y_mm")
    assert decoded.scan.laser_pose.x_mm == -1615
    assert decoded.scan.laser_pose.heading_deg == 90.5
    assert decoded.scan.sequence == ABOVE_32_BITS_SEQUENCE
    assert decoded.scan.elapsed_ns == ABOVE_32_BITS_ELAPSED_NS


def test_empty_scan_is_still_a_scan():
    decoded = decode_and_compare("client_scan_empty.bin", build_empty_scan())

    assert not decoded.scan.points
    assert decoded.WhichOneof("payload") == "scan"
    assert decoded.scan.HasField("sequence")
    assert decoded.scan.laser_pose.HasField("x_mm")
    assert decoded.scan.laser_pose.HasField("y_mm")
    assert decoded.scan.laser_pose.HasField("heading_deg")


def test_locked_keeps_zero_processing_time():
    decoded = decode_and_compare("server_locked.bin", build_locked())

    assert decoded.observation.HasField("processing_ns")


@pytest.mark.parametrize(
    ("message", "field"),
    [(None, "request_id"), ("observation", "source_sequence"), ("observation", "position")],
)
def test_expiry_has_no_request_or_scan_data(message, field):
    decoded = decode_and_compare("server_expiry.bin", build_expiry())
    owner = getattr(decoded, message) if message else decoded

    assert not owner.HasField(field)
