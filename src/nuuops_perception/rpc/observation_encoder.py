"""Observations of the core and time limits of a call as wire observations."""

from nuuops_perception.model.position_source import PositionSource
from nuuops_perception.model.search_state import SearchState
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.rpc.call_expiry import CallExpiry
from nuuops_perception.wire.v1 import perception_pb2 as pb

_WIRE_STATUS = {
    TargetStatus.IDLE: pb.TARGET_STATUS_IDLE,
    TargetStatus.ACQUIRING: pb.TARGET_STATUS_ACQUIRING,
    TargetStatus.AWAITING_CONFIRMATION: pb.TARGET_STATUS_AWAITING_CONFIRMATION,
    TargetStatus.LOCKED: pb.TARGET_STATUS_LOCKED,
    TargetStatus.LOST: pb.TARGET_STATUS_LOST,
    TargetStatus.AMBIGUOUS: pb.TARGET_STATUS_AMBIGUOUS,
    TargetStatus.STALE: pb.TARGET_STATUS_STALE,
}
_WIRE_SOURCE = {
    PositionSource.MEASURED: pb.POSITION_SOURCE_MEASURED,
    PositionSource.PREDICTED: pb.POSITION_SOURCE_PREDICTED,
}
_WIRE_SEARCH = {
    SearchState.LEARNING: pb.SEARCH_STATE_LEARNING,
    SearchState.NOBODY: pb.SEARCH_STATE_NOBODY,
    SearchState.ONE_UNSTABLE: pb.SEARCH_STATE_ONE_UNSTABLE,
    SearchState.SEVERAL: pb.SEARCH_STATE_SEVERAL,
}
_WIRE_POLICY = {
    CallExpiry.ACQUISITION: pb.POLICY_EXPIRY_ACQUISITION,
    CallExpiry.CONFIRMATION: pb.POLICY_EXPIRY_CONFIRMATION,
    CallExpiry.CALL_LIMIT: pb.POLICY_EXPIRY_CALL_LIMIT,
}


def encode_observation(
    observation: TargetObservation,
    *,
    scan_sequence: int | None,
    processing_ns: int | None,
    confirmation_left_ns: int | None = None,
) -> pb.TargetObservation:
    """Encode the observation that answers one request.

    scan_sequence is the scan that this reply answers and that the core accepted, or None
    for each other reply. An accepted scan always labels its reply, because the core omits
    the scan for a status with no target. Each other reply keeps the scan that supports
    the observation, so an ignored scan never labels an older position.

    confirmation_left_ns is the time left of an open request, which only a watch has.

    Raises:
        ValueError: The target comes from another scan than the answered one.
    """
    supporting = observation.sequence
    if scan_sequence is not None and supporting is not None and supporting != scan_sequence:
        msg = f"the target has sequence {supporting}, but the answered scan is {scan_sequence}"
        raise ValueError(msg)

    wire = pb.TargetObservation(status=_WIRE_STATUS[observation.status])
    sequence = supporting if scan_sequence is None else scan_sequence
    if sequence is not None:
        wire.source_sequence = sequence
    if processing_ns is not None:
        wire.processing_ns = processing_ns
    if confirmation_left_ns is not None:
        wire.confirmation_left_ns = confirmation_left_ns
    if observation.search_state is not None:
        wire.search_state = _WIRE_SEARCH[observation.search_state]
    _encode_target(observation, wire)
    return wire


def _encode_target(observation: TargetObservation, wire: pb.TargetObservation) -> None:
    if observation.candidate_id is not None:
        wire.candidate_id = observation.candidate_id
    if observation.position_mm is not None:
        wire.position.x_mm, wire.position.y_mm = observation.position_mm
    if observation.velocity_mm_s is not None:
        wire.velocity.x_mm_s, wire.velocity.y_mm_s = observation.velocity_mm_s
    if observation.position_source is not None:
        wire.position_source = _WIRE_SOURCE[observation.position_source]
    if observation.measurement_age_ns is not None:
        wire.measurement_age_ns = observation.measurement_age_ns


def encode_expiry(expiry: CallExpiry) -> pb.TargetObservation:
    """Encode the terminal observation of a reached limit.

    Raises:
        ValueError: The limit is OPEN. That call closes with a gRPC status.
    """
    if expiry is CallExpiry.STALE:
        return pb.TargetObservation(status=pb.TARGET_STATUS_STALE)
    if expiry not in _WIRE_POLICY:
        msg = f"{expiry.name} has no observation"
        raise ValueError(msg)
    return pb.TargetObservation(status=pb.TARGET_STATUS_IDLE, policy_expiry=_WIRE_POLICY[expiry])
