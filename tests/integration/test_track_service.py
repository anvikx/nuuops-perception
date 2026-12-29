"""The Track service must keep the wire contract on a real gRPC link.

Each test runs a server on loopback and talks to it as the Java client does. Each reply
stream is checked against the rules that the Java client applies, because that client
ends the call when a reply breaks one of them.

Most tests set the clock by hand. The server then waits in real time for at most the
time that the hand clock leaves, so the tests use the shortest stale timeout where the
server must see a limit while it waits.
"""

import asyncio
import threading
from time import monotonic_ns

import grpc
import pytest
from grpc import aio
from test_parked_tracking import (
    PERSON_DISTANCE_MM,
    POSITION_TOLERANCE_MM,
    STABLE_SCANS,
    WALL_DISTANCE_MM,
    WALL_JITTER_MM,
)

from nuuops_perception.app.session_factory import create_session
from nuuops_perception.model.search_state import SearchState
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.rpc.call_refused_error import CallRefusedError
from nuuops_perception.rpc.inference_worker import InferenceWorker
from nuuops_perception.rpc.limits import MIN_STALE_TIMEOUT_NS, OPEN_LIMIT_NS, STUCK_CORE_LIMIT_NS
from nuuops_perception.rpc.perception_service import PerceptionService
from nuuops_perception.rpc.robot_authorizer import RobotAuthorizer
from nuuops_perception.rpc.scan_timing import SLOW_ANSWER_NS
from nuuops_perception.rpc.server_binding import ServerBinding
from nuuops_perception.wire.v1 import perception_pb2 as pb
from nuuops_perception.wire.v1 import perception_pb2_grpc as pb_grpc
from synthetic_room import PlacedNetwork, room_points_mm

ROBOT = "nuusku"
STREAM_ID = 7
WATCH = pb.ParkedWatch(parked_place_id="stop-1")
POSE = pb.LaserPose(x_mm=0, y_mm=0, heading_deg=0.0)
CLOCK_ORIGIN_NS = 5_000_000_000_000
SCAN_PERIOD_NS = 100_000_000
STALE_TIMEOUT_NS = 500_000_000
# The scan of a test moves the hand clock by one period, so this leaves it one period.
SHORT_STALE_TIMEOUT_NS = 2 * SCAN_PERIOD_NS
MISS_TOLERANCE_NS = 300_000_000
SCENARIO_TIMEOUT_S = 30
HELD_JOB_TIMEOUT_S = 10
MAX_OPEN_ATTEMPTS = 200
TRACK_METHOD = "/nuuops.perception.v1.Perception/Track"
CORE_SECRET = "detector state 42"  # noqa: S105  # This is not a password.

TARGET_STATUSES = (pb.TARGET_STATUS_AWAITING_CONFIRMATION, pb.TARGET_STATUS_LOCKED)
TERMINAL_STATUSES = (
    pb.TARGET_STATUS_IDLE,
    pb.TARGET_STATUS_LOST,
    pb.TARGET_STATUS_AMBIGUOUS,
    pb.TARGET_STATUS_STALE,
)
TARGET_FIELDS = ("candidate_id", "position", "position_source", "measurement_age_ns")


def assert_target_fields_fit_the_status(seen):
    has_target = seen.status in TARGET_STATUSES
    for field in TARGET_FIELDS:
        assert seen.HasField(field) == has_target, field
    assert seen.HasField("velocity") == (seen.status == pb.TARGET_STATUS_LOCKED)
    if has_target:
        assert seen.HasField("source_sequence")

    if seen.position_source == pb.POSITION_SOURCE_MEASURED:
        assert seen.measurement_age_ns == 0
    if seen.position_source == pb.POSITION_SOURCE_PREDICTED:
        assert 0 < seen.measurement_age_ns <= MISS_TOLERANCE_NS


def assert_reply_fits_its_request(sent, reply):
    seen = reply.observation
    if seen.HasField("policy_expiry"):
        assert seen.status == pb.TARGET_STATUS_IDLE
        assert not reply.HasField("request_id")

    if not reply.HasField("request_id"):
        assert seen.status == pb.TARGET_STATUS_STALE or seen.HasField("policy_expiry")
        assert not seen.HasField("source_sequence")
        assert not seen.HasField("processing_ns")
        return

    request = sent[reply.request_id]
    if seen.HasField("processing_ns"):
        assert request.HasField("scan")
        assert seen.source_sequence == request.scan.sequence


def assert_java_client_accepts(sent, replies):
    """Fail when the Java client would end the call because of one of these replies."""
    answered = [reply.request_id for reply in replies if reply.HasField("request_id")]
    assert answered == sorted(set(answered))

    locked = [reply for reply in replies if reply.observation.status == pb.TARGET_STATUS_LOCKED]
    if locked:
        assert sent[locked[0].request_id].HasField("confirm")
        assert locked[0].observation.position_source == pb.POSITION_SOURCE_MEASURED

    for index, reply in enumerate(replies):
        assert_target_fields_fit_the_status(reply.observation)
        assert_reply_fits_its_request(sent, reply)
        if reply.observation.status in TERMINAL_STATUSES:
            assert index == len(replies) - 1


class Client:
    """One Track call as the Java client makes it: one request, then its reply."""

    def __init__(self, stage):
        self.stage = stage
        self.rpc = stage.stub.Track()
        self.sent = {}
        self.replies = []

    async def write(self, **payload):
        request_id = len(self.sent) + 1
        self.sent[request_id] = pb.ClientEvent(request_id=request_id, **payload)
        await self.rpc.write(self.sent[request_id])

    async def read(self):
        reply = await self.rpc.read()
        assert reply is not aio.EOF, "the server closed the call"
        self.replies.append(reply)
        return reply

    async def send(self, **payload):
        await self.write(**payload)
        return await self.read()

    async def open(self, robot_id=ROBOT, stale_timeout_ns=STALE_TIMEOUT_NS, watch=None):
        acquire = pb.AcquireTarget(
            center=pb.PositionMm(x_mm=PERSON_DISTANCE_MM, y_mm=0.0),
            radius_mm=400.0,
            robot_id=robot_id,
            stream_id=STREAM_ID,
            stale_timeout_ns=stale_timeout_ns,
            miss_tolerance_ns=MISS_TOLERANCE_NS,
            watch=watch,
        )
        return await self.send(acquire=acquire)

    def scan_frame(self, sequence, points_mm=((PERSON_DISTANCE_MM, 0),), age_at_send_ns=0):
        """Return the scan of this sequence. The hand clock moves by one scan period."""
        self.stage.now_ns += SCAN_PERIOD_NS
        return pb.ScanFrame(
            sequence=sequence,
            elapsed_ns=sequence * SCAN_PERIOD_NS,
            age_at_send_ns=age_at_send_ns,
            points=[pb.ScanPointMm(x_mm=x_mm, y_mm=y_mm) for x_mm, y_mm in points_mm],
            laser_pose=POSE,
        )

    async def scan(self, sequence, **changes):
        return await self.send(scan=self.scan_frame(sequence, **changes))

    async def refusal(self, **payload):
        """Send the event and return the status that closes the call."""
        with pytest.raises(aio.AioRpcError) as refused:
            await self.send(**payload)
        return refused.value

    async def closed_with(self):
        """Return the status of the call after its last reply."""
        assert await self.rpc.read() is aio.EOF
        return await self.rpc.code()


class Stage:
    """The server side of a test: the hand clock, the core double and the worker."""

    def __init__(self, session, clock_ns=None, make_session=None, authorizer=None):
        self.now_ns = CLOCK_ORIGIN_NS
        self.session = session
        self.clock_ns = clock_ns or (lambda: self.now_ns)
        self.make_session = make_session or (lambda _stale_ns, _miss_ns, _map_mm: session)
        self.authorizer = authorizer or RobotAuthorizer({})
        self.worker = InferenceWorker()
        self.channel = None
        self.stub = None
        self.clients = []

    def client(self):
        self.clients.append(Client(self))
        return self.clients[-1]

    async def opened(self, **changes):
        client = self.client()
        reply = await client.open(**changes)
        assert reply.observation.status == pb.TARGET_STATUS_ACQUIRING
        return client

    async def open_code(self, robot_id=ROBOT):
        """Open a new call and return the status of the opening."""
        client = self.client()
        try:
            await client.open(robot_id=robot_id)
        except aio.AioRpcError as refused:
            return refused.code()
        return grpc.StatusCode.OK

    async def open_code_after(self, passing_code):
        """Return the first status of a new call that is not passing_code.

        The server handles a cancelled call after the client returns, so the first new
        calls can still see the state of the old one.
        """
        for _ in range(MAX_OPEN_ATTEMPTS):
            code = await self.open_code()
            if code is not passing_code:
                return code
        pytest.fail(f"each new call got {passing_code}")

    async def worker_idle(self):
        """Wait for each job that the worker has. Its one thread runs them in order."""
        await asyncio.wrap_future(self.worker.start(lambda: None))

    async def play(self, scenario):
        service = PerceptionService(self.authorizer, self.worker, self.make_session, self.clock_ns)
        server = aio.server()
        pb_grpc.add_PerceptionServicer_to_server(service, server)
        port = ServerBinding("127.0.0.1", 0, tls=None).bind(server)
        await server.start()
        try:
            async with aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                self.channel = channel
                self.stub = pb_grpc.PerceptionStub(channel)
                await asyncio.wait_for(scenario(self), SCENARIO_TIMEOUT_S)
        finally:
            await server.stop(grace=None)
            self.worker.shutdown()

        for client in self.clients:
            assert_java_client_accepts(client.sent, client.replies)


def play(scenario, session, **stage_changes):
    asyncio.run(Stage(session, **stage_changes).play(scenario))


class HeldScan:
    """A core that holds the first scan until the test releases it."""

    def __init__(self, session):
        self.started = threading.Event()
        self.release = threading.Event()
        session.on_scan = self.hold

    def hold(self, _frame):
        self.started.set()
        assert self.release.wait(HELD_JOB_TIMEOUT_S), "the test did not release the scan"
        return TargetObservation(TargetStatus.ACQUIRING)

    async def wait_for_start(self):
        assert await asyncio.to_thread(self.started.wait, HELD_JOB_TIMEOUT_S)


def test_person_is_proposed_confirmed_and_followed_by_the_real_core(session):
    def real_session(stale_timeout_ns, miss_tolerance_ns, _map_points_mm):
        return create_session(
            PlacedNetwork((PERSON_DISTANCE_MM, 0)),
            clock_ns=stage_clock[0],
            stale_timeout_ns=stale_timeout_ns,
            miss_tolerance_ns=miss_tolerance_ns,
            background_duration_ns=0,
        )

    stage_clock = []

    def person_scan(sequence):
        wall_distance_mm = WALL_DISTANCE_MM + WALL_JITTER_MM * (sequence % 2)
        return room_points_mm((PERSON_DISTANCE_MM, 0), wall_mm=wall_distance_mm)

    async def scenario(stage):
        stage_clock.append(stage.clock_ns)
        client = await stage.opened()

        seen = [
            await client.scan(sequence, points_mm=person_scan(sequence))
            for sequence in range(STABLE_SCANS)
        ]
        proposed = seen[-1].observation
        assert [reply.observation.source_sequence for reply in seen] == list(range(STABLE_SCANS))
        assert all(reply.observation.HasField("processing_ns") for reply in seen)
        assert proposed.status == pb.TARGET_STATUS_AWAITING_CONFIRMATION

        confirm = pb.ConfirmTarget(candidate_id=proposed.candidate_id)
        locked = (await client.send(confirm=confirm)).observation
        assert locked.status == pb.TARGET_STATUS_LOCKED
        assert locked.source_sequence == STABLE_SCANS - 1

        followed = (
            await client.scan(STABLE_SCANS, points_mm=person_scan(STABLE_SCANS))
        ).observation
        assert followed.status == pb.TARGET_STATUS_LOCKED
        assert followed.candidate_id == proposed.candidate_id
        assert followed.source_sequence == STABLE_SCANS
        assert abs(followed.position.x_mm - PERSON_DISTANCE_MM) <= POSITION_TOLERANCE_MM
        assert abs(followed.position.y_mm) <= POSITION_TOLERANCE_MM

        cancelled = await client.send(cancel=pb.CancelTracking())
        assert cancelled.observation.status == pb.TARGET_STATUS_IDLE
        assert await client.closed_with() is grpc.StatusCode.OK

    play(scenario, session, make_session=real_session)


def test_interruption_of_the_scan_stream_ends_the_call_with_lost(session):
    async def scenario(stage):
        client = await stage.opened()
        interrupted = pb.StreamInterrupted(reason=pb.SCAN_INTERRUPT_REASON_NO_NEW_SCAN)

        reply = await client.send(interrupted=interrupted)

        assert reply.observation.status == pb.TARGET_STATUS_LOST
        assert await client.closed_with() is grpc.StatusCode.OK

    play(scenario, session)


def test_silent_client_gets_stale_when_the_stale_timeout_passes(session):
    """This test uses the real clock, so the server waits the shortest stale timeout."""

    async def scenario(stage):
        client = await stage.opened(stale_timeout_ns=MIN_STALE_TIMEOUT_NS)

        expired = await client.read()

        assert expired == pb.ServerEvent(
            observation=pb.TargetObservation(status=pb.TARGET_STATUS_STALE)
        )
        assert await client.closed_with() is grpc.StatusCode.OK

    play(scenario, session, clock_ns=monotonic_ns)


def test_scan_that_comes_after_the_stale_timeout_does_not_reach_the_core(session):
    async def scenario(stage):
        client = await stage.opened()
        stage.now_ns += STALE_TIMEOUT_NS

        expired = await client.scan(sequence=1)

        assert not expired.HasField("request_id")
        assert expired.observation.status == pb.TARGET_STATUS_STALE
        assert stage.session.frames == []
        assert await client.closed_with() is grpc.StatusCode.OK

    play(scenario, session)


def test_scan_that_was_too_old_when_sent_does_not_reach_the_core(session):
    async def scenario(stage):
        client = await stage.opened()

        expired = await client.scan(sequence=1, age_at_send_ns=STALE_TIMEOUT_NS)

        assert not expired.HasField("request_id")
        assert expired.observation.status == pb.TARGET_STATUS_STALE
        assert stage.session.frames == []

    play(scenario, session)


def test_call_with_no_acquisition_in_time_is_closed_with_a_status(session):
    """The first clock read is the creation of the call. Each later read is past the limit."""
    reads = iter([CLOCK_ORIGIN_NS])

    def late_clock_ns():
        return next(reads, CLOCK_ORIGIN_NS + OPEN_LIMIT_NS)

    async def scenario(stage):
        assert await stage.open_code() is grpc.StatusCode.DEADLINE_EXCEEDED
        assert stage.session.acquired == []

    play(scenario, session, clock_ns=late_clock_ns)


def test_robot_has_one_call_and_is_free_after_the_client_ends_it(session):
    async def scenario(stage):
        first = await stage.opened()

        assert await stage.open_code() is grpc.StatusCode.ALREADY_EXISTS
        # The refused call must not end or change the call that owns the robot.
        assert (await first.scan(sequence=1)).observation.source_sequence == 1

        await first.rpc.done_writing()
        assert await first.closed_with() is grpc.StatusCode.OK
        await stage.opened()

    play(scenario, session)


def test_robot_is_free_after_the_client_disconnects(session):
    async def scenario(stage):
        first = await stage.opened()

        first.rpc.cancel()

        freed = await stage.open_code_after(grpc.StatusCode.ALREADY_EXISTS)
        assert freed is grpc.StatusCode.OK

    play(scenario, session)


def test_new_calls_are_refused_while_the_core_works_for_a_disconnected_call(session):
    held = HeldScan(session)

    async def scenario(stage):
        first = await stage.opened()
        try:
            await first.write(scan=first.scan_frame(sequence=1))
            await held.wait_for_start()

            first.rpc.cancel()

            refusal = await stage.open_code_after(grpc.StatusCode.ALREADY_EXISTS)
            assert refusal is grpc.StatusCode.UNAVAILABLE
        finally:
            held.release.set()

        await stage.worker_idle()
        await stage.opened()

    play(scenario, session)


def test_scans_that_arrive_during_a_held_scan_are_answered_in_order(session):
    """The core is not thread safe, so an early scan must wait and must not be dropped."""
    held = HeldScan(session)
    core_order = []

    def hold_and_note(frame):
        core_order.append(("start", frame.sequence))
        observation = held.hold(frame)
        core_order.append(("end", frame.sequence))
        return observation

    session.on_scan = hold_and_note
    # The client replaced scan 2 and scan 4 with newer ones.
    sequences = (1, 3, 5, 6)

    async def scenario(stage):
        client = await stage.opened()
        try:
            for sequence in sequences:
                await client.write(scan=client.scan_frame(sequence=sequence))
            await held.wait_for_start()
            assert core_order == [("start", 1)]
        finally:
            held.release.set()

        replies = [await client.read() for _ in sequences]
        assert [reply.observation.source_sequence for reply in replies] == list(sequences)

    play(scenario, session)
    assert core_order == [(step, sequence) for sequence in sequences for step in ("start", "end")]


def test_limit_ends_the_call_while_the_core_works_and_the_worker_stays_busy(session):
    held = HeldScan(session)

    async def scenario(stage):
        first = await stage.opened(stale_timeout_ns=SHORT_STALE_TIMEOUT_NS)
        try:
            await first.write(scan=first.scan_frame(sequence=1))
            await held.wait_for_start()

            stage.now_ns += SHORT_STALE_TIMEOUT_NS
            expired = await first.read()

            assert not expired.HasField("request_id")
            assert expired.observation.status == pb.TARGET_STATUS_STALE
            assert await first.closed_with() is grpc.StatusCode.OK
            assert await stage.open_code() is grpc.StatusCode.UNAVAILABLE
        finally:
            held.release.set()

        await stage.worker_idle()
        await stage.opened()

    play(scenario, session)


def test_watch_waits_longer_than_the_stale_timeout_for_a_slow_scan(session):
    held = HeldScan(session)

    def hold_and_see_nobody(frame):
        held.hold(frame)
        return TargetObservation(TargetStatus.ACQUIRING, search_state=SearchState.NOBODY)

    session.on_scan = hold_and_see_nobody

    async def scenario(stage):
        client = await stage.opened(watch=WATCH)
        try:
            await client.write(scan=client.scan_frame(sequence=1))
            await held.wait_for_start()
            stage.now_ns += STALE_TIMEOUT_NS
        finally:
            held.release.set()

        assert (await client.read()).observation.search_state == pb.SEARCH_STATE_NOBODY
        following = await client.scan(sequence=2)
        assert following.observation.search_state == pb.SEARCH_STATE_NOBODY

    play(scenario, session)


def test_stuck_scan_ends_a_watch(session):
    """This test uses the real clock, so it lasts as long as the limit."""
    held = HeldScan(session)

    async def scenario(stage):
        client = await stage.opened(watch=WATCH)
        try:
            sent_ns = monotonic_ns()
            await client.write(scan=client.scan_frame(sequence=1))
            await held.wait_for_start()

            expired = await client.read()

            assert monotonic_ns() - sent_ns >= STUCK_CORE_LIMIT_NS
            assert not expired.HasField("request_id")
            assert expired.observation.status == pb.TARGET_STATUS_STALE
            assert await client.closed_with() is grpc.StatusCode.OK
        finally:
            held.release.set()

    play(scenario, session, clock_ns=monotonic_ns)


def test_failure_of_the_core_closes_the_call_and_hides_its_text(session, caplog):
    def fail(_frame):
        raise RuntimeError(CORE_SECRET)

    session.on_scan = fail

    async def scenario(stage):
        client = await stage.opened()

        refused = await client.refusal(scan=client.scan_frame(sequence=1))

        assert refused.code() is grpc.StatusCode.INTERNAL
        assert CORE_SECRET not in str(refused.details())
        await stage.opened()

    play(scenario, session)

    # The operator still needs the cause, so the server log keeps it.
    assert CORE_SECRET in caplog.text


def test_event_with_no_payload_is_refused_as_malformed(session):
    async def scenario(stage):
        client = stage.client()

        refused = await client.refusal()

        assert refused.code() is grpc.StatusCode.INVALID_ARGUMENT

    play(scenario, session)


@pytest.mark.parametrize(
    "raw",
    [b"\x12\xff", b"\x08\x01\x12\x04\x1a\x02\xff\xfe"],
    ids=["cut message", "robot name that is no text"],
)
def test_bytes_that_are_no_client_event_are_refused_as_malformed(session, raw):
    async def scenario(stage):
        rpc = stage.channel.stream_stream(TRACK_METHOD)()
        await rpc.write(raw)

        with pytest.raises(aio.AioRpcError) as refused:
            await rpc.read()

        assert refused.value.code() is grpc.StatusCode.INVALID_ARGUMENT
        assert stage.session.acquired == []

    play(scenario, session)


def test_scan_before_the_acquisition_is_refused(session):
    async def scenario(stage):
        client = stage.client()

        refused = await client.refusal(scan=client.scan_frame(sequence=1))

        assert refused.code() is grpc.StatusCode.FAILED_PRECONDITION
        assert stage.session.frames == []

    play(scenario, session)


class RefusingAuthorizer:
    """Refuses each robot. The real one refuses only a TLS client, and the stage has no TLS."""

    def authorize(self, _auth_context, _robot_id):
        detail = "the caller is not allowed for this robot"
        raise CallRefusedError(grpc.StatusCode.PERMISSION_DENIED, detail)


def test_robot_that_the_configuration_does_not_allow_is_refused(session, caplog):
    async def scenario(stage):
        assert await stage.open_code() is grpc.StatusCode.PERMISSION_DENIED
        assert stage.session.acquired == []

    play(scenario, session, authorizer=RefusingAuthorizer())

    # The client gets the refusal, but the operator of the server sees only the log.
    assert "refused with PERMISSION_DENIED: the caller is not allowed for this robot" in caplog.text


def test_slow_answer_over_the_link_is_logged(session, caplog):
    """The service must report each send to its call, or no answer can be logged as slow."""

    def slow(_frame):
        stage_clock.now_ns += SLOW_ANSWER_NS
        return TargetObservation(TargetStatus.ACQUIRING)

    session.on_scan = slow
    stage_clock = Stage(session)

    async def scenario(stage):
        client = await stage.opened()
        await client.scan(sequence=1)
        # The reply to the next scan proves that the server noted the send of the first.
        session.on_scan = None
        await client.scan(sequence=2)

    with caplog.at_level("INFO"):
        asyncio.run(stage_clock.play(scenario))

    slow_lines = [text for text in caplog.messages if "slow answer" in text]
    assert len(slow_lines) == 1
    assert "slow answer to scan 1, 200 ms" in slow_lines[0]
