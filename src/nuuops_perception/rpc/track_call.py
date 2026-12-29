"""State of one Track call: its robot slot, its session, its time limits and its replies."""

import logging
from collections.abc import Callable

import grpc
import numpy as np
from numpy.typing import NDArray

from nuuops_perception.model.acquisition_zone import AcquisitionZone
from nuuops_perception.model.parked_place import ParkedPlace
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.rpc.call_deadlines import CallDeadlines
from nuuops_perception.rpc.call_expiry import CallExpiry
from nuuops_perception.rpc.call_kind import CallKind
from nuuops_perception.rpc.call_refused_error import CallRefusedError
from nuuops_perception.rpc.confirmation_request import ConfirmationRequest
from nuuops_perception.rpc.core_answer import CoreAnswer
from nuuops_perception.rpc.observation_encoder import encode_expiry, encode_observation
from nuuops_perception.rpc.robot_slots import RobotSlots
from nuuops_perception.rpc.scan_timing import ScanTiming
from nuuops_perception.rpc.wire_decoder import decode_map_mm, decode_place, decode_scan, decode_zone
from nuuops_perception.service.perception_session import PerceptionSession
from nuuops_perception.wire.v1 import perception_pb2 as pb

# Arguments: stale_timeout_ns, miss_tolerance_ns and the static map points in mm of the
# AcquireTarget. The session must read the same clock as its TrackCall, or the two freshness
# deadlines differ.
SessionFactory = Callable[[int, int, NDArray[np.float64] | None], PerceptionSession]
CoreJob = Callable[[], CoreAnswer]

_LOG = logging.getLogger(__name__)

_ACTIVE = (TargetStatus.ACQUIRING, TargetStatus.AWAITING_CONFIRMATION, TargetStatus.LOCKED)


class TrackCall:
    """Turns the checked client events of one call into core jobs and replies.

    The owner calls begin() for an event, runs the returned job on the one thread that
    owns the core, and gives the answer to finish(). After the send of each reply it calls
    sent(). The job touches only the session and the clock. All other state stays on the
    thread of the owner, so expire() can end the call from the time limits alone while a job
    is still busy.

    The owner calls close() when the call ends for any reason.
    """

    def __init__(
        self, slots: RobotSlots, session_factory: SessionFactory, clock_ns: Callable[[], int]
    ) -> None:
        self._slots = slots
        self._session_factory = session_factory
        self._clock_ns = clock_ns
        opened_ns = clock_ns()
        self._deadlines = CallDeadlines(opened_ns)
        self._kind = CallKind.ATTEMPT
        self._confirmation = ConfirmationRequest()
        self._slot: tuple[str, int] | None = None
        self._session: PerceptionSession | None = None
        self._stream_id = 0
        self._request_id = 0
        self._receipt_ns = opened_ns
        # The scan that the request in progress brought and that is a new measurement.
        self._scan_sequence: int | None = None
        self._scan_timing = ScanTiming(opened_ns)
        # The candidate that the request in progress confirms, and the one of the last reply.
        self._confirming_id: str | None = None
        self._proposed_id: str | None = None
        self._is_locked = False
        self._is_ended = False

    @property
    def is_ended(self) -> bool:
        """True after a terminal reply. The call accepts no more events."""
        return self._is_ended

    def next_deadline_ns(self) -> int:
        return self._deadlines.next_deadline_ns()

    def begin(self, event: pb.ClientEvent, receipt_ns: int) -> CoreJob:
        """Accept a checked event that came at receipt_ns and return its core job.

        Raises:
            CallRefusedError: ALREADY_EXISTS when another call owns the robot.
        """
        self._request_id = event.request_id
        self._receipt_ns = receipt_ns
        self._scan_sequence = None
        self._confirming_id = None

        job = self._begin_payload(event, receipt_ns)
        self._deadlines.core_started(receipt_ns)
        return job

    def finish(self, answer: CoreAnswer, now_ns: int) -> pb.ServerEvent:
        """Return the reply to the event of the last begin().

        A limit that is reached at now_ns replaces a reply that does not end the call.
        A terminal answer of the core is sent as it is.

        Raises:
            ValueError: A watch searches, but the core gave no search state. A client reads
                that as a server that does not know the watch.
        """
        observation = answer.observation
        if (
            self._kind is CallKind.WATCH
            and observation.status is TargetStatus.ACQUIRING
            and observation.search_state is None
        ):
            msg = "a watch needs the search state of each search"
            raise ValueError(msg)
        if self._scan_sequence is not None:
            self._scan_timing.answered(answer, now_ns)
        self._deadlines.core_answered(now_ns)
        self._mirror(observation, now_ns)
        self._log_candidate(observation)

        if observation.status in _ACTIVE:
            expired = self.expire(now_ns)
            if expired is not None:
                self._scan_timing.replaced()
                return expired
        else:
            self._end(observation.status.name)

        # A scan that expired in the core was not processed.
        is_processed = (
            self._scan_sequence is not None and observation.status is not TargetStatus.STALE
        )
        return pb.ServerEvent(
            request_id=self._request_id,
            observation=encode_observation(
                observation,
                scan_sequence=self._scan_sequence,
                processing_ns=answer.processing_ns if is_processed else None,
                confirmation_left_ns=self._confirmation.left_ns(now_ns),
            ),
        )

    def sent(self, now_ns: int) -> None:
        """Note that the last reply was sent at now_ns, and log a slow scan answer."""
        slow_answer = self._scan_timing.sent(now_ns)
        if slow_answer is not None:
            self._log(slow_answer)

    def expire(self, now_ns: int) -> pb.ServerEvent | None:
        """Return the terminal event of a reached limit, or None while all limits hold.

        Raises:
            CallRefusedError: DEADLINE_EXCEEDED when no AcquireTarget came in time.
        """
        expiry = self._deadlines.expiry(now_ns)
        if expiry is None:
            return None

        if expiry is CallExpiry.OPEN:
            detail = "no AcquireTarget came in time"
            raise CallRefusedError(grpc.StatusCode.DEADLINE_EXCEEDED, detail)

        self._end(expiry.name)
        return pb.ServerEvent(observation=encode_expiry(expiry))

    def close(self) -> None:
        """Free the robot if this call owns it. A second close does nothing."""
        if self._slot is None:
            return

        if not self._is_ended:
            self._log("the call closed with no terminal observation")
        now_ns = self._clock_ns()
        for detail in self._scan_timing.end_details(now_ns):
            self._log(detail)
        self._log(self._scan_timing.summary(now_ns))

        robot_id, claim = self._slot
        self._slot = None
        self._slots.release(robot_id, claim)

    def _begin_payload(self, event: pb.ClientEvent, receipt_ns: int) -> CoreJob:
        payload = event.WhichOneof("payload")
        match payload:
            case "acquire":
                return self._begin_acquire(event.acquire, receipt_ns)
            case "scan":
                return self._begin_scan(event.scan, receipt_ns)
            case "confirm":
                return self._begin_confirm(event.confirm.candidate_id, receipt_ns)
            case "cancel":
                return self._timed(self._open_session().cancel)
            case "interrupted":
                session = self._open_session()
                stream_id = self._stream_id
                return self._timed(lambda: session.interrupt(stream_id))
            case "request_confirmation":
                candidate_id = event.request_confirmation.candidate_id
                self._confirmation.open(candidate_id, receipt_ns)
                self._log(f"the confirmation of {candidate_id!r} is requested")
            case "withdraw_confirmation":
                self._confirmation.withdraw()
                self._log("the request to confirm is withdrawn")
            case _:
                msg = f"no core job for the payload {payload}"
                raise RuntimeError(msg)
        return self._timed(self._open_session().current)

    def _begin_acquire(self, acquire: pb.AcquireTarget, receipt_ns: int) -> CoreJob:
        claim = self._slots.claim(acquire.robot_id)
        if claim is None:
            detail = "the robot already has a call"
            raise CallRefusedError(grpc.StatusCode.ALREADY_EXISTS, detail)
        self._slot = (acquire.robot_id, claim)

        map_points_mm = decode_map_mm(acquire)
        session = self._session_factory(
            acquire.stale_timeout_ns, acquire.miss_tolerance_ns, map_points_mm
        )
        self._session = session
        self._stream_id = acquire.stream_id

        stream_id = acquire.stream_id
        zone = decode_zone(acquire)
        place = decode_place(acquire)
        self._kind = CallKind.ATTEMPT if place is None else CallKind.WATCH
        self._deadlines.opened(receipt_ns, acquire.stale_timeout_ns, self._kind)
        self._log_start(zone, place)
        self._log_wall_filter(map_points_mm)

        if place is None:
            return self._timed(lambda: session.acquire(stream_id, zone))
        return self._timed(lambda: session.watch(stream_id, zone, place))

    def _begin_confirm(self, candidate_id: str, receipt_ns: int) -> CoreJob:
        session = self._open_session()
        self._confirming_id = candidate_id
        # Without an open request the operator did not see this candidate, so nothing locks.
        if self._kind is CallKind.WATCH and not self._confirmation.allows(candidate_id, receipt_ns):
            return self._timed(session.current)
        return self._timed(lambda: session.confirm(candidate_id))

    def _begin_scan(self, scan: pb.ScanFrame, receipt_ns: int) -> CoreJob:
        session = self._open_session()
        is_new_measurement = self._deadlines.accept_scan(
            sequence=scan.sequence,
            elapsed_ns=scan.elapsed_ns,
            age_at_send_ns=scan.age_at_send_ns,
            receipt_ns=receipt_ns,
        )
        if not is_new_measurement:
            return self._timed(session.current)

        self._scan_sequence = scan.sequence
        self._scan_timing.received(
            sequence=scan.sequence, receipt_ns=receipt_ns, age_at_send_ns=scan.age_at_send_ns
        )
        frame = decode_scan(scan, self._stream_id)
        age_at_send_ns = scan.age_at_send_ns
        clock_ns = self._clock_ns

        def observe() -> TargetObservation:
            # The scan also aged while it waited for the core. The core must judge the
            # deadline of the scan before it at the receipt, as the call did.
            waited_ns = clock_ns() - receipt_ns
            return session.observe(frame, age_ns=age_at_send_ns + waited_ns, waited_ns=waited_ns)

        return self._timed(observe, lambda: session.detection_ns)

    def _timed(
        self,
        call_core: Callable[[], TargetObservation],
        read_detection_ns: Callable[[], int] = lambda: 0,
    ) -> CoreJob:
        clock_ns = self._clock_ns
        receipt_ns = self._receipt_ns

        def job() -> CoreAnswer:
            started_ns = clock_ns()
            observation = call_core()
            return CoreAnswer(
                observation,
                receipt_ns=receipt_ns,
                started_ns=started_ns,
                ended_ns=clock_ns(),
                detection_ns=read_detection_ns(),
            )

        return job

    def _open_session(self) -> PerceptionSession:
        if self._session is None:
            msg = "the call has no acquisition"
            raise RuntimeError(msg)
        return self._session

    def _mirror(self, observation: TargetObservation, now_ns: int) -> None:
        """Apply the answer of the core to the limits and to the open request."""
        is_proposal = observation.status is TargetStatus.AWAITING_CONFIRMATION
        self._confirmation.show(observation.candidate_id if is_proposal else None)

        match observation.status:
            case TargetStatus.AWAITING_CONFIRMATION if observation.candidate_id is not None:
                self._deadlines.proposed(observation.candidate_id, now_ns)
            case TargetStatus.ACQUIRING:
                self._deadlines.proposal_ended(now_ns)
            case TargetStatus.LOCKED:
                self._deadlines.locked(now_ns)
                if not self._is_locked:
                    self._is_locked = True
                    self._log(f"the target {observation.candidate_id} is locked")
            case _:
                pass

    def _log_start(self, zone: AcquisitionZone, place: ParkedPlace | None) -> None:
        kind = "an attempt" if place is None else f"a watch at {place.place_id!r}"
        x_mm, y_mm = zone.center_mm
        self._log(f"{kind} starts, within {zone.radius_mm:.0f} mm of ({x_mm:.0f}, {y_mm:.0f})")

    def _log_wall_filter(self, map_points_mm: NDArray[np.float64] | None) -> None:
        if map_points_mm is None:
            self._log("the wall filter is off, because the call has no map")
        else:
            self._log(f"the wall filter is on, with {len(map_points_mm)} map points")

    def _log_candidate(self, observation: TargetObservation) -> None:
        """Log a new or dropped candidate and a confirmation without effect.

        The search states get no lines of their own, because they can change with each scan.
        """
        if self._confirming_id is not None and observation.status is not TargetStatus.LOCKED:
            self._log(f"the confirmation of {self._confirming_id!r} locked nothing")

        is_proposal = observation.status is TargetStatus.AWAITING_CONFIRMATION
        proposed_id = observation.candidate_id if is_proposal else None
        if proposed_id == self._proposed_id:
            return

        if proposed_id is not None and observation.position_mm is not None:
            x_mm, y_mm = observation.position_mm
            self._log(f"the candidate {proposed_id} is at ({x_mm:.0f}, {y_mm:.0f})")
        elif observation.status is TargetStatus.ACQUIRING:
            state = observation.search_state
            seen = "" if state is None else f", the search sees {state.name}"
            self._log(f"the candidate {self._proposed_id} is dropped{seen}")
        self._proposed_id = proposed_id

    def _end(self, reason: str) -> None:
        self._is_ended = True
        self._log(f"the call ended with {reason}")

    def _log(self, message: str) -> None:
        # The slot exists from the first event that a call accepts until close().
        robot_id = None if self._slot is None else self._slot[0]
        _LOG.info("robot %s: %s", robot_id, message)
