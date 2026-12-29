"""One call must give each request the reply that the Java client accepts, and end at a limit.

The clock is set by hand, so each limit is reached at an exact time.
"""

from dataclasses import replace

import grpc
import pytest

from nuuops_perception.model.acquisition_zone import AcquisitionZone
from nuuops_perception.model.position_source import PositionSource
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.rpc.call_refused_error import CallRefusedError
from nuuops_perception.rpc.limits import CONFIRM_LIMIT_NS, LOCK_LIMIT_NS, OPEN_LIMIT_NS
from nuuops_perception.rpc.robot_slots import RobotSlots
from nuuops_perception.rpc.track_call import TrackCall
from nuuops_perception.wire.v1 import perception_pb2 as pb

ROBOT = "nuusku"
STREAM_ID = 7
POSE = pb.LaserPose(x_mm=0, y_mm=0, heading_deg=0.0)
CREATED_NS = 7_000_000_000_000
STALE_TIMEOUT_NS = 500_000_000
MISS_TOLERANCE_NS = 300_000_000
SCAN_PERIOD_NS = 100_000_000
CORE_TIME_NS = 4_000_000
QUEUE_TIME_NS = 9_000_000
AGE_AT_SEND_NS = 20_000_000


class Bench:
    """A call, the clock that the test moves, and the core double behind the call."""

    def __init__(self, session, slots=None):
        self.now_ns = CREATED_NS
        self.session = session
        self.slots = slots or RobotSlots()
        self.made_with = None
        self.request_id = 0
        self.call = TrackCall(self.slots, self.make_session, lambda: self.now_ns)

    def make_session(self, stale_timeout_ns, miss_tolerance_ns, _map_points_mm):
        self.made_with = (stale_timeout_ns, miss_tolerance_ns)
        return self.session

    def send(self, **payload):
        """Give one event to the call and run its job, as the service does."""
        self.request_id += 1
        event = pb.ClientEvent(request_id=self.request_id, **payload)
        job = self.call.begin(event, self.now_ns)
        reply = self.call.finish(job(), self.now_ns)
        self.call.sent(self.now_ns)
        return reply

    def open(self, static_map=None):
        acquire = pb.AcquireTarget(
            center=pb.PositionMm(x_mm=1600.0, y_mm=0.0),
            radius_mm=400.0,
            robot_id=ROBOT,
            stream_id=STREAM_ID,
            stale_timeout_ns=STALE_TIMEOUT_NS,
            miss_tolerance_ns=MISS_TOLERANCE_NS,
            static_map=static_map,
        )
        return self.send(acquire=acquire)

    def scan(self, sequence, age_at_send_ns=0):
        """Send the scan of this sequence one scan period after the last event."""
        self.now_ns += SCAN_PERIOD_NS
        frame = pb.ScanFrame(
            sequence=sequence,
            elapsed_ns=sequence * SCAN_PERIOD_NS,
            age_at_send_ns=age_at_send_ns,
            points=[pb.ScanPointMm(x_mm=1600, y_mm=sequence)],
            laser_pose=POSE,
        )
        return self.send(scan=frame)

    def scan_until(self, until_ns, first_sequence):
        """Keep the scans fresh until until_ns. Return the last reply."""
        sequence = first_sequence
        reply = None
        while self.now_ns + SCAN_PERIOD_NS < until_ns:
            reply = self.scan(sequence)
            sequence += 1
        return reply


@pytest.fixture
def bench(session):
    return Bench(session)


def proposal(frame, candidate_id="abc"):
    return TargetObservation(
        TargetStatus.AWAITING_CONFIRMATION,
        stream_id=frame.stream_id,
        sequence=frame.sequence,
        candidate_id=candidate_id,
        position_mm=(1600.0, 0.0),
        position_source=PositionSource.MEASURED,
        measurement_age_ns=0,
    )


def locked(frame):
    return replace(proposal(frame), status=TargetStatus.LOCKED, velocity_mm_s=(0.0, 0.0))


def test_acquisition_opens_the_session_with_the_limits_of_the_client(bench):
    reply = bench.open()

    assert reply == pb.ServerEvent(
        request_id=1, observation=pb.TargetObservation(status=pb.TARGET_STATUS_ACQUIRING)
    )
    assert bench.made_with == (STALE_TIMEOUT_NS, MISS_TOLERANCE_NS)
    assert bench.session.acquired == [
        (STREAM_ID, AcquisitionZone(center_mm=(1600.0, 0.0), radius_mm=400.0))
    ]
    assert not bench.call.is_ended


def test_second_call_for_the_robot_is_refused_until_the_first_closes(bench, session):
    bench.open()
    second = Bench(session, bench.slots)

    with pytest.raises(CallRefusedError) as refused:
        second.open()
    assert refused.value.code is grpc.StatusCode.ALREADY_EXISTS

    # The refused call owns nothing, so its close must not free the robot of the first.
    second.call.close()
    with pytest.raises(CallRefusedError):
        Bench(session, bench.slots).open()

    bench.call.close()
    bench.call.close()
    assert Bench(session, bench.slots).open().observation.status == pb.TARGET_STATUS_ACQUIRING


def test_new_scan_reply_names_the_scan_and_the_time_of_the_core(bench):
    bench.open()

    def take_time(_frame):
        bench.now_ns += CORE_TIME_NS
        return TargetObservation(TargetStatus.ACQUIRING)

    bench.session.on_scan = take_time

    reply = bench.scan(sequence=3)

    assert reply == pb.ServerEvent(
        request_id=2,
        observation=pb.TargetObservation(
            status=pb.TARGET_STATUS_ACQUIRING, source_sequence=3, processing_ns=CORE_TIME_NS
        ),
    )
    frame = bench.session.frames[0]
    assert (frame.stream_id, frame.sequence, frame.points_mm) == (STREAM_ID, 3, ((1600, 3),))


def test_scan_age_counts_the_send_age_and_the_wait_for_the_core(bench):
    """The core must not take a scan that waited in the queue for a fresh one."""
    bench.open()
    bench.now_ns += SCAN_PERIOD_NS
    frame = pb.ScanFrame(sequence=1, elapsed_ns=1, age_at_send_ns=AGE_AT_SEND_NS, laser_pose=POSE)
    job = bench.call.begin(pb.ClientEvent(request_id=2, scan=frame), bench.now_ns)

    bench.now_ns += QUEUE_TIME_NS
    job()

    assert bench.session.ages_ns == [AGE_AT_SEND_NS + QUEUE_TIME_NS]
    # The core judges the earlier deadline at the arrival of the scan, not at the job start.
    assert bench.session.waits_ns == [QUEUE_TIME_NS]


def test_repeated_scan_gets_the_current_observation_and_no_processing_time(bench):
    bench.open()
    bench.session.on_scan = proposal
    bench.scan(sequence=5)

    reply = bench.scan(sequence=5)

    assert len(bench.session.frames) == 1
    assert reply.request_id == 3
    assert reply.observation.source_sequence == 5
    assert not reply.observation.HasField("processing_ns")


def test_confirmation_locks_and_its_reply_has_no_processing_time(bench):
    bench.open()
    bench.session.on_scan = proposal
    bench.scan(sequence=1)

    reply = bench.send(confirm=pb.ConfirmTarget(candidate_id="abc"))

    assert bench.session.confirmed == ["abc"]
    assert reply.request_id == 3
    assert reply.observation.status == pb.TARGET_STATUS_LOCKED
    assert reply.observation.source_sequence == 1
    assert not reply.observation.HasField("processing_ns")
    assert not bench.call.is_ended


def test_lock_stops_the_limits_to_lock_and_to_confirm(bench):
    bench.open()
    bench.session.on_scan = proposal
    bench.scan(sequence=1)
    bench.send(confirm=pb.ConfirmTarget(candidate_id="abc"))
    bench.session.on_scan = locked

    reply = bench.scan_until(CREATED_NS + 2 * LOCK_LIMIT_NS, first_sequence=2)

    assert reply.observation.status == pb.TARGET_STATUS_LOCKED
    assert bench.call.expire(bench.now_ns) is None


def test_no_lock_in_time_ends_the_call(bench):
    bench.open()
    bench.scan_until(CREATED_NS + LOCK_LIMIT_NS, first_sequence=1)
    bench.now_ns = CREATED_NS + LOCK_LIMIT_NS

    reply = bench.scan(sequence=10_000)

    assert reply == pb.ServerEvent(
        observation=pb.TargetObservation(
            status=pb.TARGET_STATUS_IDLE, policy_expiry=pb.POLICY_EXPIRY_ACQUISITION
        )
    )
    assert bench.call.is_ended


def test_no_confirmation_in_time_ends_the_call(bench):
    bench.open()
    bench.session.on_scan = proposal
    bench.scan(sequence=1)
    proposed_ns = bench.now_ns

    bench.scan_until(proposed_ns + CONFIRM_LIMIT_NS, first_sequence=2)
    assert bench.call.expire(bench.now_ns) is None
    bench.now_ns = proposed_ns + CONFIRM_LIMIT_NS

    assert bench.call.expire(bench.now_ns).observation.policy_expiry == (
        pb.POLICY_EXPIRY_CONFIRMATION
    )


def test_proposal_that_ends_stops_the_limit_to_confirm(bench):
    bench.open()
    bench.session.on_scan = proposal
    bench.scan(sequence=1)
    proposed_ns = bench.now_ns
    bench.session.on_scan = lambda _frame: TargetObservation(TargetStatus.ACQUIRING)

    bench.scan_until(proposed_ns + CONFIRM_LIMIT_NS + SCAN_PERIOD_NS, first_sequence=2)

    assert bench.call.expire(bench.now_ns) is None


def test_missing_scans_end_the_call_with_a_bare_stale_event(bench):
    bench.open()
    bench.now_ns += STALE_TIMEOUT_NS

    expired = bench.call.expire(bench.now_ns)

    assert expired == pb.ServerEvent(
        observation=pb.TargetObservation(status=pb.TARGET_STATUS_STALE)
    )
    assert bench.call.is_ended


def test_scan_that_expired_in_the_core_is_not_reported_as_processed(bench):
    bench.open()
    bench.session.on_scan = lambda _frame: TargetObservation(TargetStatus.STALE)

    reply = bench.scan(sequence=1)

    assert reply == pb.ServerEvent(
        request_id=2,
        observation=pb.TargetObservation(status=pb.TARGET_STATUS_STALE, source_sequence=1),
    )
    assert bench.call.is_ended


def test_terminal_answer_of_the_core_wins_over_a_limit_reached_later(bench):
    bench.open()
    bench.session.on_scan = lambda _frame: TargetObservation(TargetStatus.AMBIGUOUS)
    bench.now_ns += SCAN_PERIOD_NS
    frame = pb.ScanFrame(sequence=1, elapsed_ns=1, age_at_send_ns=0, laser_pose=POSE)
    job = bench.call.begin(pb.ClientEvent(request_id=2, scan=frame), bench.now_ns)
    answer = job()

    reply = bench.call.finish(answer, bench.now_ns + STALE_TIMEOUT_NS)

    assert reply.request_id == 2
    assert reply.observation.status == pb.TARGET_STATUS_AMBIGUOUS


def test_limit_reached_while_the_core_worked_replaces_a_reply_that_continues(bench):
    bench.open()
    bench.now_ns += SCAN_PERIOD_NS
    frame = pb.ScanFrame(sequence=1, elapsed_ns=1, age_at_send_ns=0, laser_pose=POSE)
    job = bench.call.begin(pb.ClientEvent(request_id=2, scan=frame), bench.now_ns)
    answer = job()

    reply = bench.call.finish(answer, bench.now_ns + STALE_TIMEOUT_NS)

    assert reply == pb.ServerEvent(observation=pb.TargetObservation(status=pb.TARGET_STATUS_STALE))


def test_cancellation_ends_the_call_with_idle(bench):
    bench.open()

    reply = bench.send(cancel=pb.CancelTracking())

    assert reply == pb.ServerEvent(
        request_id=2, observation=pb.TargetObservation(status=pb.TARGET_STATUS_IDLE)
    )
    assert bench.call.is_ended


def test_interruption_of_the_stream_ends_the_call_with_lost(bench):
    bench.open()
    interrupted = pb.StreamInterrupted(reason=pb.SCAN_INTERRUPT_REASON_SOURCE_LOST)

    reply = bench.send(interrupted=interrupted)

    assert bench.session.interrupted == [STREAM_ID]
    assert reply.observation.status == pb.TARGET_STATUS_LOST
    assert bench.call.is_ended


def test_call_with_no_acquisition_in_time_closes_with_a_status(bench):
    assert bench.call.expire(CREATED_NS + OPEN_LIMIT_NS - 1) is None

    with pytest.raises(CallRefusedError) as refused:
        bench.call.expire(CREATED_NS + OPEN_LIMIT_NS)

    assert refused.value.code is grpc.StatusCode.DEADLINE_EXCEEDED


def test_event_before_the_acquisition_is_a_defect_of_the_owner(bench):
    """The checker refuses this order first, so the call must not guess a session."""
    with pytest.raises(RuntimeError, match="acquisition"):
        bench.call.begin(pb.ClientEvent(request_id=1, cancel=pb.CancelTracking()), CREATED_NS)
