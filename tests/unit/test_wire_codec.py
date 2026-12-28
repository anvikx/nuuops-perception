"""The adapter must not change a fact between the wire and the core.

The Java client refuses a reply that breaks a field rule, so each rule has a test here.
"""

import numpy as np
import pytest

from nuuops_perception.model.acquisition_zone import AcquisitionZone
from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.position_source import PositionSource
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.rpc.call_expiry import CallExpiry
from nuuops_perception.rpc.observation_encoder import encode_expiry, encode_observation
from nuuops_perception.rpc.wire_decoder import decode_map_mm, decode_scan, decode_zone
from nuuops_perception.wire.v1 import perception_pb2 as pb

STREAM_ID = 7
SEQUENCE = 41
OTHER_SEQUENCE = 40
PROCESSING_NS = 3_000_000
AGE_NS = 200_000_000
POSE = pb.LaserPose(x_mm=1615, y_mm=836, heading_deg=90.0)

TARGET_FIELDS = ("candidate_id", "position", "velocity", "position_source", "measurement_age_ns")


def locked(source=PositionSource.MEASURED, age_ns=0):
    return TargetObservation(
        TargetStatus.LOCKED,
        stream_id=STREAM_ID,
        sequence=SEQUENCE,
        candidate_id="abc",
        position_mm=(1600.5, -20.25),
        velocity_mm_s=(10.0, -400.0),
        position_source=source,
        measurement_age_ns=age_ns,
    )


def test_zone_keeps_center_and_radius():
    acquire = pb.AcquireTarget(center=pb.PositionMm(x_mm=1600.5, y_mm=-3.0), radius_mm=400.0)

    assert decode_zone(acquire) == AcquisitionZone(center_mm=(1600.5, -3.0), radius_mm=400.0)


def test_scan_keeps_points_in_beam_order_and_takes_the_stream_of_the_call():
    scan = pb.ScanFrame(
        sequence=SEQUENCE,
        elapsed_ns=900,
        age_at_send_ns=5,
        points=[pb.ScanPointMm(x_mm=3, y_mm=-4), pb.ScanPointMm(x_mm=-1, y_mm=2)],
        laser_pose=POSE,
    )

    assert decode_scan(scan, STREAM_ID) == ScanFrame(
        stream_id=STREAM_ID,
        sequence=SEQUENCE,
        elapsed_ns=900,
        points_mm=((3, -4), (-1, 2)),
        laser_pose=LaserPose(1615, 836, 90.0),
    )


def test_empty_scan_is_a_valid_frame():
    scan = pb.ScanFrame(sequence=0, elapsed_ns=0, age_at_send_ns=0, laser_pose=POSE)

    assert decode_scan(scan, STREAM_ID).points_mm == ()


def test_decodes_laser_pose():
    scan = pb.ScanFrame(
        sequence=0,
        elapsed_ns=0,
        age_at_send_ns=0,
        laser_pose=pb.LaserPose(x_mm=-1615, y_mm=836, heading_deg=-0.5),
    )

    assert decode_scan(scan, STREAM_ID).laser_pose == LaserPose(-1615, 836, -0.5)


def test_decodes_explicit_zero_pose():
    pose = pb.LaserPose(x_mm=0, y_mm=0, heading_deg=0.0)
    scan = pb.ScanFrame(sequence=0, elapsed_ns=0, age_at_send_ns=0, laser_pose=pose)

    assert decode_scan(scan, STREAM_ID).laser_pose == LaserPose(0, 0, 0.0)


def test_measured_lock_carries_each_target_field():
    wire = encode_observation(locked(), scan_sequence=SEQUENCE, processing_ns=PROCESSING_NS)

    assert wire == pb.TargetObservation(
        status=pb.TARGET_STATUS_LOCKED,
        source_sequence=SEQUENCE,
        candidate_id="abc",
        position=pb.PositionMm(x_mm=1600.5, y_mm=-20.25),
        velocity=pb.VelocityMmS(x_mm_s=10.0, y_mm_s=-400.0),
        processing_ns=PROCESSING_NS,
        position_source=pb.POSITION_SOURCE_MEASURED,
        measurement_age_ns=0,
    )
    # Java reads the presence of the age, and a measured age is a present zero.
    assert wire.HasField("measurement_age_ns")


def test_predicted_position_says_so_and_carries_its_age():
    wire = encode_observation(
        locked(PositionSource.PREDICTED, AGE_NS), scan_sequence=SEQUENCE, processing_ns=None
    )

    assert wire.position_source == pb.POSITION_SOURCE_PREDICTED
    assert wire.measurement_age_ns == AGE_NS


def test_proposal_has_no_velocity():
    proposal = TargetObservation(
        TargetStatus.AWAITING_CONFIRMATION,
        stream_id=STREAM_ID,
        sequence=SEQUENCE,
        candidate_id="abc",
        position_mm=(1.0, 2.0),
        position_source=PositionSource.MEASURED,
        measurement_age_ns=0,
    )

    wire = encode_observation(proposal, scan_sequence=None, processing_ns=None)

    assert wire.status == pb.TARGET_STATUS_AWAITING_CONFIRMATION
    assert not wire.HasField("velocity")


def test_reply_to_no_scan_reports_the_scan_that_supports_the_observation():
    """A confirmation or an ignored scan must not put its own label on an older position."""
    wire = encode_observation(locked(), scan_sequence=None, processing_ns=None)

    assert wire.source_sequence == SEQUENCE
    assert not wire.HasField("processing_ns")


def test_accepted_scan_gives_its_sequence_to_a_status_with_no_target():
    """The core omits the scan for ACQUIRING, and Java needs it to free the scan in flight."""
    searching = TargetObservation(TargetStatus.ACQUIRING)

    wire = encode_observation(searching, scan_sequence=SEQUENCE, processing_ns=PROCESSING_NS)

    assert wire.source_sequence == SEQUENCE
    assert wire.processing_ns == PROCESSING_NS
    assert not any(wire.HasField(field) for field in TARGET_FIELDS)


def test_observation_with_no_supporting_scan_has_no_sequence():
    wire = encode_observation(
        TargetObservation(TargetStatus.ACQUIRING), scan_sequence=None, processing_ns=None
    )

    assert wire.status == pb.TARGET_STATUS_ACQUIRING
    assert not wire.HasField("source_sequence")
    assert not wire.HasField("processing_ns")
    assert not wire.HasField("policy_expiry")


def test_target_of_another_scan_than_the_answered_one_is_a_defect():
    """The Java client ends the call when a processing time has a scan that is not its own."""
    with pytest.raises(ValueError, match="sequence"):
        encode_observation(locked(), scan_sequence=OTHER_SEQUENCE, processing_ns=PROCESSING_NS)


@pytest.mark.parametrize(
    ("status", "wire_status"),
    [
        (TargetStatus.IDLE, pb.TARGET_STATUS_IDLE),
        (TargetStatus.ACQUIRING, pb.TARGET_STATUS_ACQUIRING),
        (TargetStatus.LOST, pb.TARGET_STATUS_LOST),
        (TargetStatus.AMBIGUOUS, pb.TARGET_STATUS_AMBIGUOUS),
        (TargetStatus.STALE, pb.TARGET_STATUS_STALE),
    ],
)
def test_each_status_with_no_target_has_its_wire_value(status, wire_status):
    wire = encode_observation(TargetObservation(status), scan_sequence=None, processing_ns=None)

    assert wire == pb.TargetObservation(status=wire_status)


def test_stale_expiry_is_a_bare_stale_observation():
    assert encode_expiry(CallExpiry.STALE) == pb.TargetObservation(status=pb.TARGET_STATUS_STALE)


@pytest.mark.parametrize(
    ("expiry", "reason"),
    [
        (CallExpiry.ACQUISITION, pb.POLICY_EXPIRY_ACQUISITION),
        (CallExpiry.CONFIRMATION, pb.POLICY_EXPIRY_CONFIRMATION),
        (CallExpiry.CALL_LIMIT, pb.POLICY_EXPIRY_CALL_LIMIT),
    ],
)
def test_policy_limit_is_idle_with_its_reason(expiry, reason):
    assert encode_expiry(expiry) == pb.TargetObservation(
        status=pb.TARGET_STATUS_IDLE, policy_expiry=reason
    )


def test_limit_to_open_has_no_observation():
    """A call that did not open closes with a gRPC status, so nothing can encode it."""
    with pytest.raises(ValueError, match="OPEN"):
        encode_expiry(CallExpiry.OPEN)


def test_map_keeps_the_pairs_and_the_signs():
    static_map = pb.StaticMap(x_mm=[-1500, 0, 2**31 - 1], y_mm=[250, 0, -(2**31)])

    points_mm = decode_map_mm(pb.AcquireTarget(static_map=static_map))

    np.testing.assert_array_equal(points_mm, [[-1500, 250], [0, 0], [2**31 - 1, -(2**31)]])
    assert points_mm.dtype == np.float64


def test_acquisition_without_a_map_gives_none():
    assert decode_map_mm(pb.AcquireTarget()) is None
