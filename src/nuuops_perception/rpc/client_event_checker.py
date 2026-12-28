"""Checks of the client events of one call."""

import math

import grpc
from google.protobuf.message import Message

from nuuops_perception.rpc.call_refused_error import CallRefusedError
from nuuops_perception.rpc.limits import (
    MAX_MAP_POINTS,
    MAX_MISS_TOLERANCE_NS,
    MAX_SCAN_POINTS,
    MAX_STALE_TIMEOUT_NS,
    MIN_MISS_TOLERANCE_NS,
    MIN_STALE_TIMEOUT_NS,
)
from nuuops_perception.wire.v1 import perception_pb2 as pb

KNOWN_INTERRUPT_REASONS = frozenset(
    {
        pb.SCAN_INTERRUPT_REASON_SOURCE_LOST,
        pb.SCAN_INTERRUPT_REASON_NO_NEW_SCAN,
    }
)

_WATCH_PAYLOADS = ("request_confirmation", "withdraw_confirmation")


def _invalid(detail: str) -> CallRefusedError:
    return CallRefusedError(grpc.StatusCode.INVALID_ARGUMENT, detail)


def _require(message: Message, *fields: str) -> None:
    # A missing field differs from a present zero, so presence is checked and not the value.
    for field in fields:
        if not message.HasField(field):
            detail = f"{message.DESCRIPTOR.name}.{field} is missing"
            raise _invalid(detail)


def _require_range(name: str, value: int, minimum: int, maximum: int) -> None:
    if not minimum <= value <= maximum:
        detail = f"{name} must be from {minimum} to {maximum}"
        raise _invalid(detail)


def _require_not_negative(message: Message, *fields: str) -> None:
    _require(message, *fields)
    for field in fields:
        if getattr(message, field) < 0:
            detail = f"{message.DESCRIPTOR.name}.{field} is negative"
            raise _invalid(detail)


def _require_text(message: Message, field: str) -> None:
    _require(message, field)
    if not getattr(message, field):
        detail = f"{message.DESCRIPTOR.name}.{field} is empty"
        raise _invalid(detail)


def _check_map(static_map: pb.StaticMap) -> None:
    if len(static_map.x_mm) != len(static_map.y_mm):
        detail = "StaticMap.x_mm and StaticMap.y_mm differ in length"
        raise _invalid(detail)
    # A client that sends a map wants the filter, so an empty map must not turn it off.
    _require_range("the number of points in StaticMap", len(static_map.x_mm), 1, MAX_MAP_POINTS)


def _check_acquire(acquire: pb.AcquireTarget) -> None:
    _require(acquire, "center", "radius_mm", "robot_id", "stale_timeout_ns", "miss_tolerance_ns")
    _require(acquire.center, "x_mm", "y_mm")
    _require_not_negative(acquire, "stream_id")

    zone = (acquire.center.x_mm, acquire.center.y_mm, acquire.radius_mm)
    if not all(math.isfinite(number) for number in zone):
        detail = "the acquisition zone is not finite"
        raise _invalid(detail)
    if acquire.radius_mm <= 0:
        detail = "AcquireTarget.radius_mm must be positive"
        raise _invalid(detail)
    if not acquire.robot_id:
        detail = "AcquireTarget.robot_id is empty"
        raise _invalid(detail)
    if acquire.HasField("watch"):
        _require_text(acquire.watch, "parked_place_id")
    if acquire.HasField("static_map"):
        _check_map(acquire.static_map)

    _require_range(
        "AcquireTarget.stale_timeout_ns",
        acquire.stale_timeout_ns,
        MIN_STALE_TIMEOUT_NS,
        MAX_STALE_TIMEOUT_NS,
    )
    _require_range(
        "AcquireTarget.miss_tolerance_ns",
        acquire.miss_tolerance_ns,
        MIN_MISS_TOLERANCE_NS,
        MAX_MISS_TOLERANCE_NS,
    )


def _check_scan(scan: pb.ScanFrame) -> None:
    if len(scan.points) > MAX_SCAN_POINTS:
        detail = f"a scan can have {MAX_SCAN_POINTS} points at most"
        raise CallRefusedError(grpc.StatusCode.RESOURCE_EXHAUSTED, detail)

    _require_not_negative(scan, "sequence", "elapsed_ns", "age_at_send_ns")
    for point in scan.points:
        _require(point, "x_mm", "y_mm")

    # A missing pose must not read as the origin, so a zero is accepted only when sent.
    _require(scan, "laser_pose")
    _require(scan.laser_pose, "x_mm", "y_mm", "heading_deg")
    if not math.isfinite(scan.laser_pose.heading_deg):
        detail = "LaserPose.heading_deg is not finite"
        raise _invalid(detail)


def _check_interrupted(interrupted: pb.StreamInterrupted) -> None:
    _require(interrupted, "reason")
    # An unknown number is a reason of a newer client that this server cannot act on.
    if interrupted.reason not in KNOWN_INTERRUPT_REASONS:
        detail = "StreamInterrupted.reason is not a known reason"
        raise _invalid(detail)


class ClientEventChecker:
    """Refuses a client event that breaks the envelope, the order or the field rules.

    One checker serves one call, because the request order is a property of the call.
    A scan that is only out of order is not refused here: it gets the current observation.
    """

    def __init__(self) -> None:
        self._last_request_id = 0
        self._is_open = False
        self._is_watch = False

    def check(self, event: pb.ClientEvent) -> None:
        """Accept the event or refuse the call.

        Raises:
            CallRefusedError: The event breaks a rule. The call must close with its status.
        """
        self._check_request_id(event)
        payload = event.WhichOneof("payload")
        self._check_order(payload)

        match payload:
            case "acquire":
                _check_acquire(event.acquire)
                self._is_open = True
                self._is_watch = event.acquire.HasField("watch")
            case "scan":
                _check_scan(event.scan)
            case "confirm":
                _require_text(event.confirm, "candidate_id")
            case "request_confirmation":
                _require_text(event.request_confirmation, "candidate_id")
            case "interrupted":
                _check_interrupted(event.interrupted)
            case _:
                # CancelTracking and WithdrawConfirmation have no field. The call identifies
                # the acquisition.
                pass

    def _check_request_id(self, event: pb.ClientEvent) -> None:
        _require(event, "request_id")
        # Gaps are valid: the client can drop a scan that it replaced with a newer one.
        if event.request_id <= self._last_request_id:
            detail = "ClientEvent.request_id must increase and start at 1 or above"
            raise _invalid(detail)
        self._last_request_id = event.request_id

    def _check_order(self, payload: str | None) -> None:
        if payload is None:
            detail = "ClientEvent has no known payload"
            raise _invalid(detail)
        if payload == "acquire" and self._is_open:
            detail = "the call already has an acquisition"
            raise CallRefusedError(grpc.StatusCode.FAILED_PRECONDITION, detail)
        if payload != "acquire" and not self._is_open:
            detail = "the first event must be AcquireTarget"
            raise CallRefusedError(grpc.StatusCode.FAILED_PRECONDITION, detail)
        if payload in _WATCH_PAYLOADS and not self._is_watch:
            detail = "the call is not a watch"
            raise CallRefusedError(grpc.StatusCode.FAILED_PRECONDITION, detail)
