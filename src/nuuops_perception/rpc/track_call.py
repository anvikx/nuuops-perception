"""State of one Track call: its robot slot, its session, its time limits and its replies."""

from collections.abc import Callable

import grpc

from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.rpc.call_deadlines import CallDeadlines
from nuuops_perception.rpc.call_expiry import CallExpiry
from nuuops_perception.rpc.call_refused_error import CallRefusedError
from nuuops_perception.rpc.core_answer import CoreAnswer
from nuuops_perception.rpc.observation_encoder import encode_expiry, encode_observation
from nuuops_perception.rpc.robot_slots import RobotSlots
from nuuops_perception.rpc.wire_decoder import decode_scan, decode_zone
from nuuops_perception.service.perception_session import PerceptionSession
from nuuops_perception.wire.v1 import perception_pb2 as pb

# Arguments: stale_timeout_ns and miss_tolerance_ns of the AcquireTarget. The session must
# read the same clock as its TrackCall, or the two freshness deadlines differ.
SessionFactory = Callable[[int, int], PerceptionSession]
CoreJob = Callable[[], CoreAnswer]

_ACTIVE = (TargetStatus.ACQUIRING, TargetStatus.AWAITING_CONFIRMATION, TargetStatus.LOCKED)


class TrackCall:
    """Turns the checked client events of one call into core jobs and replies.

    The owner calls begin() for an event, runs the returned job on the one thread that
    owns the core, and gives the answer to finish(). The job touches only the session and
    the clock. All other state stays on the thread of the owner, so expire() can end the
    call from the time limits alone while a job is still busy.

    The owner calls close() when the call ends for any reason.
    """

    def __init__(
        self, slots: RobotSlots, session_factory: SessionFactory, clock_ns: Callable[[], int]
    ) -> None:
        self._slots = slots
        self._session_factory = session_factory
        self._clock_ns = clock_ns
        self._deadlines = CallDeadlines(clock_ns())
        self._slot: tuple[str, int] | None = None
        self._session: PerceptionSession | None = None
        self._stream_id = 0
        self._request_id = 0
        # The scan that the request in progress brought and that is a new measurement.
        self._scan_sequence: int | None = None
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
        self._scan_sequence = None

        match event.WhichOneof("payload"):
            case "acquire":
                return self._begin_acquire(event.acquire, receipt_ns)
            case "scan":
                return self._begin_scan(event.scan, receipt_ns)
            case "confirm":
                session = self._open_session()
                candidate_id = event.confirm.candidate_id
                return self._timed(lambda: session.confirm(candidate_id))
            case "cancel":
                return self._timed(self._open_session().cancel)
            case _:
                session = self._open_session()
                stream_id = self._stream_id
                return self._timed(lambda: session.interrupt(stream_id))

    def finish(self, answer: CoreAnswer, now_ns: int) -> pb.ServerEvent:
        """Return the reply to the event of the last begin().

        A limit that is reached at now_ns replaces a reply that does not end the call.
        A terminal answer of the core is sent as it is.
        """
        observation = answer.observation
        self._mirror(observation, now_ns)

        if observation.status in _ACTIVE:
            expired = self.expire(now_ns)
            if expired is not None:
                return expired
        else:
            self._is_ended = True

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
            ),
        )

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

        self._is_ended = True
        return pb.ServerEvent(observation=encode_expiry(expiry))

    def close(self) -> None:
        """Free the robot if this call owns it. A second close does nothing."""
        if self._slot is None:
            return

        robot_id, claim = self._slot
        self._slot = None
        self._slots.release(robot_id, claim)

    def _begin_acquire(self, acquire: pb.AcquireTarget, receipt_ns: int) -> CoreJob:
        claim = self._slots.claim(acquire.robot_id)
        if claim is None:
            detail = "the robot already has a call"
            raise CallRefusedError(grpc.StatusCode.ALREADY_EXISTS, detail)
        self._slot = (acquire.robot_id, claim)

        session = self._session_factory(acquire.stale_timeout_ns, acquire.miss_tolerance_ns)
        self._session = session
        self._stream_id = acquire.stream_id
        self._deadlines.opened(receipt_ns, acquire.stale_timeout_ns)

        stream_id = acquire.stream_id
        zone = decode_zone(acquire)
        return self._timed(lambda: session.acquire(stream_id, zone))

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
        frame = decode_scan(scan, self._stream_id)
        age_at_send_ns = scan.age_at_send_ns
        clock_ns = self._clock_ns

        def observe() -> TargetObservation:
            # The scan also aged while it waited for the core. The core must judge the
            # deadline of the scan before it at the receipt, as the call did.
            waited_ns = clock_ns() - receipt_ns
            return session.observe(frame, age_ns=age_at_send_ns + waited_ns, waited_ns=waited_ns)

        return self._timed(observe)

    def _timed(self, call_core: Callable[[], TargetObservation]) -> CoreJob:
        clock_ns = self._clock_ns

        def job() -> CoreAnswer:
            started_ns = clock_ns()
            observation = call_core()
            return CoreAnswer(observation, clock_ns() - started_ns)

        return job

    def _open_session(self) -> PerceptionSession:
        if self._session is None:
            msg = "the call has no acquisition"
            raise RuntimeError(msg)
        return self._session

    def _mirror(self, observation: TargetObservation, now_ns: int) -> None:
        """Apply the answer of the core to the limits to confirm and to lock."""
        match observation.status:
            case TargetStatus.AWAITING_CONFIRMATION if observation.candidate_id is not None:
                self._deadlines.proposed(observation.candidate_id, now_ns)
            case TargetStatus.ACQUIRING:
                self._deadlines.proposal_ended(now_ns)
            case TargetStatus.LOCKED:
                self._deadlines.locked(now_ns)
            case _:
                pass
