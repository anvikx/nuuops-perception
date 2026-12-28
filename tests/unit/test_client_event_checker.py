"""A client event that breaks the contract must end the call before it reaches the core."""

import math

import grpc
import pytest

from nuuops_perception.rpc.call_refused_error import CallRefusedError
from nuuops_perception.rpc.client_event_checker import ClientEventChecker
from nuuops_perception.rpc.limits import (
    MAX_MAP_POINTS,
    MAX_MISS_TOLERANCE_NS,
    MAX_SCAN_POINTS,
    MAX_STALE_TIMEOUT_NS,
    MIN_STALE_TIMEOUT_NS,
)
from nuuops_perception.wire.v1 import perception_pb2 as pb

UNKNOWN_REASON = 99


def acquire(request_id=1, **changes):
    fields = {
        "center": pb.PositionMm(x_mm=-1200.5, y_mm=0.0),
        "radius_mm": 750.0,
        "robot_id": "nuusku",
        "stream_id": 0,
        "stale_timeout_ns": 500_000_000,
        "miss_tolerance_ns": 0,
    } | changes
    present = {name: value for name, value in fields.items() if value is not None}
    return pb.ClientEvent(request_id=request_id, acquire=pb.AcquireTarget(**present))


def scan(request_id, **changes):
    fields = {
        "sequence": 0,
        "elapsed_ns": 0,
        "age_at_send_ns": 0,
        "laser_pose": pb.LaserPose(x_mm=-1615, y_mm=836, heading_deg=90.5),
    } | changes
    present = {name: value for name, value in fields.items() if value is not None}
    return pb.ClientEvent(request_id=request_id, scan=pb.ScanFrame(**present))


def open_checker():
    checker = ClientEventChecker()
    checker.check(acquire())
    return checker


def refusal(checker, event):
    with pytest.raises(CallRefusedError) as raised:
        checker.check(event)
    return raised.value.code


def test_valid_call_is_accepted():
    checker = open_checker()

    checker.check(scan(2, points=[pb.ScanPointMm(x_mm=0, y_mm=-250)]))
    checker.check(pb.ClientEvent(request_id=3, confirm=pb.ConfirmTarget(candidate_id="c-1")))
    checker.check(
        pb.ClientEvent(
            request_id=4,
            interrupted=pb.StreamInterrupted(reason=pb.SCAN_INTERRUPT_REASON_NO_NEW_SCAN),
        )
    )
    checker.check(pb.ClientEvent(request_id=5, cancel=pb.CancelTracking()))


def test_explicit_zeros_are_present_values():
    # Proto3 presence: a zero that was sent is not a missing field.
    ClientEventChecker().check(
        acquire(center=pb.PositionMm(x_mm=0.0, y_mm=0.0), stream_id=0, miss_tolerance_ns=0)
    )


def test_request_gaps_are_valid():
    # The client drops a scan that it replaced, so its request number never arrives.
    checker = open_checker()

    checker.check(scan(7))
    checker.check(scan(40, sequence=5, elapsed_ns=1))


@pytest.mark.parametrize("request_id", [0, -1])
def test_first_request_id_below_one_is_refused(request_id):
    assert refusal(ClientEventChecker(), acquire(request_id)) is grpc.StatusCode.INVALID_ARGUMENT


def test_missing_request_id_is_refused():
    event = pb.ClientEvent(acquire=acquire().acquire)

    assert refusal(ClientEventChecker(), event) is grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize("request_id", [3, 2])
def test_repeated_or_lower_request_id_is_refused(request_id):
    checker = open_checker()
    checker.check(scan(3))

    assert refusal(checker, scan(request_id, sequence=1)) is grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize("is_open", [False, True], ids=["first event", "open call"])
def test_event_with_no_payload_is_refused(is_open):
    # A payload of a newer schema decodes as no payload here. The server cannot act on it.
    checker = open_checker() if is_open else ClientEventChecker()

    assert refusal(checker, pb.ClientEvent(request_id=2)) is grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize(
    "event",
    [
        scan(1),
        pb.ClientEvent(request_id=1, confirm=pb.ConfirmTarget(candidate_id="c-1")),
        pb.ClientEvent(request_id=1, cancel=pb.CancelTracking()),
        pb.ClientEvent(
            request_id=1,
            interrupted=pb.StreamInterrupted(reason=pb.SCAN_INTERRUPT_REASON_SOURCE_LOST),
        ),
    ],
    ids=["scan", "confirm", "cancel", "interrupted"],
)
def test_event_before_the_acquisition_is_refused(event):
    assert refusal(ClientEventChecker(), event) is grpc.StatusCode.FAILED_PRECONDITION


def test_second_acquisition_in_one_call_is_refused():
    assert refusal(open_checker(), acquire(2)) is grpc.StatusCode.FAILED_PRECONDITION


def test_refused_acquisition_does_not_open_the_call():
    checker = ClientEventChecker()
    refusal(checker, acquire(radius_mm=0.0))

    assert refusal(checker, scan(2)) is grpc.StatusCode.FAILED_PRECONDITION


@pytest.mark.parametrize(
    "field",
    ["center", "radius_mm", "robot_id", "stream_id", "stale_timeout_ns", "miss_tolerance_ns"],
)
def test_acquisition_with_a_missing_field_is_refused(field):
    # The wire has no default for a tracking parameter: Java owns the configuration.
    event = acquire(**{field: None})

    assert refusal(ClientEventChecker(), event) is grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize(
    "changes",
    [
        {"center": pb.PositionMm(x_mm=1.0)},
        {"center": pb.PositionMm(y_mm=1.0)},
        {"center": pb.PositionMm(x_mm=math.nan, y_mm=0.0)},
        {"center": pb.PositionMm(x_mm=0.0, y_mm=math.inf)},
        {"radius_mm": math.inf},
        {"radius_mm": 0.0},
        {"radius_mm": -1.0},
        {"robot_id": ""},
        {"stream_id": -1},
        {"stale_timeout_ns": MIN_STALE_TIMEOUT_NS - 1},
        {"stale_timeout_ns": MAX_STALE_TIMEOUT_NS + 1},
        {"miss_tolerance_ns": -1},
        {"miss_tolerance_ns": MAX_MISS_TOLERANCE_NS + 1},
    ],
)
def test_acquisition_with_an_invalid_value_is_refused(changes):
    event = acquire(**changes)

    assert refusal(ClientEventChecker(), event) is grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize(
    "changes",
    [
        {"stale_timeout_ns": MIN_STALE_TIMEOUT_NS},
        {"stale_timeout_ns": MAX_STALE_TIMEOUT_NS},
        {"miss_tolerance_ns": MAX_MISS_TOLERANCE_NS},
    ],
)
def test_tracking_parameter_at_its_bound_is_accepted(changes):
    ClientEventChecker().check(acquire(**changes))


@pytest.mark.parametrize("field", ["sequence", "elapsed_ns", "age_at_send_ns"])
@pytest.mark.parametrize("value", [None, -1])
def test_scan_with_a_missing_or_negative_counter_is_refused(field, value):
    event = scan(2, **{field: value})

    assert refusal(open_checker(), event) is grpc.StatusCode.INVALID_ARGUMENT


def test_scan_with_an_explicit_zero_pose_is_accepted():
    pose = pb.LaserPose(x_mm=0, y_mm=0, heading_deg=0.0)

    open_checker().check(scan(2, laser_pose=pose))


def test_scan_without_a_pose_is_refused():
    # A missing pose must not read as the origin: the laser could stand anywhere.
    event = scan(2, laser_pose=None)

    assert refusal(open_checker(), event) is grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize("field", ["x_mm", "y_mm", "heading_deg"])
def test_scan_with_a_partial_pose_is_refused(field):
    present = {"x_mm": 1, "y_mm": 2, "heading_deg": 3.0}
    del present[field]
    event = scan(2, laser_pose=pb.LaserPose(**present))

    assert refusal(open_checker(), event) is grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize("heading_deg", [math.nan, math.inf, -math.inf])
def test_scan_with_a_heading_that_is_not_finite_is_refused(heading_deg):
    pose = pb.LaserPose(x_mm=0, y_mm=0, heading_deg=heading_deg)

    assert refusal(open_checker(), scan(2, laser_pose=pose)) is grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize("point", [pb.ScanPointMm(x_mm=10), pb.ScanPointMm(y_mm=10)])
def test_scan_point_with_a_missing_coordinate_is_refused(point):
    event = scan(2, points=[pb.ScanPointMm(x_mm=1, y_mm=1), point])

    assert refusal(open_checker(), event) is grpc.StatusCode.INVALID_ARGUMENT


def acquire_with_map(x_count, y_count):
    return acquire(static_map=pb.StaticMap(x_mm=[1] * x_count, y_mm=[1] * y_count))


@pytest.mark.parametrize("count", [1, MAX_MAP_POINTS])
def test_map_with_an_allowed_number_of_points_is_accepted(count):
    ClientEventChecker().check(acquire_with_map(count, count))


@pytest.mark.parametrize(("x_count", "y_count"), [(0, 0), (0, 1), (2, 1), (1, 2)])
def test_map_that_is_empty_or_has_an_incomplete_point_is_refused(x_count, y_count):
    event = acquire_with_map(x_count, y_count)

    assert refusal(ClientEventChecker(), event) is grpc.StatusCode.INVALID_ARGUMENT


def test_map_with_too_many_points_is_refused():
    event = acquire_with_map(MAX_MAP_POINTS + 1, MAX_MAP_POINTS + 1)

    assert refusal(ClientEventChecker(), event) is grpc.StatusCode.INVALID_ARGUMENT


def test_scan_with_the_most_points_is_accepted():
    points = [pb.ScanPointMm(x_mm=1, y_mm=1)] * MAX_SCAN_POINTS

    open_checker().check(scan(2, points=points))


def test_scan_with_too_many_points_is_refused():
    points = [pb.ScanPointMm(x_mm=1, y_mm=1)] * (MAX_SCAN_POINTS + 1)

    assert refusal(open_checker(), scan(2, points=points)) is grpc.StatusCode.RESOURCE_EXHAUSTED


@pytest.mark.parametrize("confirm", [pb.ConfirmTarget(), pb.ConfirmTarget(candidate_id="")])
def test_confirmation_with_no_candidate_is_refused(confirm):
    event = pb.ClientEvent(request_id=2, confirm=confirm)

    assert refusal(open_checker(), event) is grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize(
    "interrupted",
    [
        pb.StreamInterrupted(),
        pb.StreamInterrupted(reason=pb.SCAN_INTERRUPT_REASON_UNSPECIFIED),
        pb.StreamInterrupted(reason=UNKNOWN_REASON),
    ],
    ids=["missing", "unspecified", "unknown"],
)
def test_interrupt_with_no_known_reason_is_refused(interrupted):
    event = pb.ClientEvent(request_id=2, interrupted=interrupted)

    assert refusal(open_checker(), event) is grpc.StatusCode.INVALID_ARGUMENT


def test_refusal_detail_names_the_field():
    with pytest.raises(CallRefusedError, match=r"AcquireTarget\.robot_id is missing"):
        ClientEventChecker().check(acquire(robot_id=None))


@pytest.mark.parametrize(
    ("sequence", "elapsed_ns"), [(4, 900), (5, 800), (6, 700)], ids=["sequence", "same", "time"]
)
def test_scan_that_is_not_newer_is_not_a_reason_to_end_the_call(sequence, elapsed_ns):
    # The client gets the current observation for it. Only the envelope can end the call.
    checker = open_checker()
    checker.check(scan(2, sequence=5, elapsed_ns=800))

    checker.check(scan(3, sequence=sequence, elapsed_ns=elapsed_ns))
