"""A watch must run without a limit until the lock, and lock only on an open request."""

import grpc
import pytest
from test_track_call import (
    CREATED_NS,
    MISS_TOLERANCE_NS,
    ROBOT,
    SCAN_PERIOD_NS,
    STALE_TIMEOUT_NS,
    STREAM_ID,
    Bench,
    locked,
    proposal,
)

from nuuops_perception.model.parked_place import ParkedPlace
from nuuops_perception.model.search_state import SearchState
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.rpc.call_refused_error import CallRefusedError
from nuuops_perception.rpc.client_event_checker import ClientEventChecker
from nuuops_perception.rpc.limits import CALL_LIMIT_NS, CONFIRM_LIMIT_NS
from nuuops_perception.wire.v1 import perception_pb2 as pb

LAST_SCAN_IN_TIME = (CALL_LIMIT_NS + CONFIRM_LIMIT_NS) // SCAN_PERIOD_NS


def acquire(watch):
    return pb.AcquireTarget(
        center=pb.PositionMm(x_mm=1600.0, y_mm=0.0),
        radius_mm=400.0,
        robot_id=ROBOT,
        stream_id=STREAM_ID,
        stale_timeout_ns=STALE_TIMEOUT_NS,
        miss_tolerance_ns=MISS_TOLERANCE_NS,
        watch=watch,
    )


def nobody(_frame):
    return TargetObservation(TargetStatus.ACQUIRING, search_state=SearchState.NOBODY)


class WatchBench(Bench):
    def __init__(self, session):
        super().__init__(session)
        self.opened = self.send(acquire=acquire(pb.ParkedWatch(parked_place_id="stop-1")))

    def see(self, answer, sequence=1):
        self.session.on_scan = answer
        return self.scan(sequence).observation

    def request(self, candidate_id="abc"):
        request = pb.RequestConfirmation(candidate_id=candidate_id)
        return self.send(request_confirmation=request).observation

    def withdraw(self):
        return self.send(withdraw_confirmation=pb.WithdrawConfirmation()).observation

    def confirm(self, candidate_id="abc"):
        return self.send(confirm=pb.ConfirmTarget(candidate_id=candidate_id)).observation


@pytest.fixture
def bench(session):
    return WatchBench(session)


def test_watch_opens_with_its_place_and_says_that_it_learns(bench):
    assert bench.opened.observation == pb.TargetObservation(
        status=pb.TARGET_STATUS_ACQUIRING, search_state=pb.SEARCH_STATE_LEARNING
    )
    assert [place for _, _, place in bench.session.watched] == [ParkedPlace(ROBOT, "stop-1")]
    assert not bench.session.acquired


@pytest.mark.parametrize(
    ("state", "wire_state"),
    [
        (SearchState.LEARNING, pb.SEARCH_STATE_LEARNING),
        (SearchState.NOBODY, pb.SEARCH_STATE_NOBODY),
        (SearchState.ONE_UNSTABLE, pb.SEARCH_STATE_ONE_UNSTABLE),
        (SearchState.SEVERAL, pb.SEARCH_STATE_SEVERAL),
    ],
)
def test_each_search_state_reaches_the_client(bench, state, wire_state):
    answer = TargetObservation(TargetStatus.ACQUIRING, search_state=state)

    assert bench.see(lambda _frame: answer).search_state == wire_state


def test_watch_has_no_limit_before_the_lock(bench):
    bench.session.on_scan = nobody
    bench.scan_until(CREATED_NS + CALL_LIMIT_NS, first_sequence=1)
    bench.session.on_scan = proposal

    last_ns = CREATED_NS + CALL_LIMIT_NS + 2 * CONFIRM_LIMIT_NS
    reply = bench.scan_until(last_ns, first_sequence=LAST_SCAN_IN_TIME)

    assert reply.observation.status == pb.TARGET_STATUS_AWAITING_CONFIRMATION
    assert not reply.observation.HasField("confirmation_left_ns")


def test_missing_scans_still_end_a_watch(bench):
    bench.now_ns += STALE_TIMEOUT_NS

    expired = bench.call.expire(bench.now_ns)

    assert expired.observation == pb.TargetObservation(status=pb.TARGET_STATUS_STALE)


def test_confirmation_without_a_request_locks_nothing(bench):
    bench.see(proposal)

    assert bench.confirm().status == pb.TARGET_STATUS_AWAITING_CONFIRMATION
    assert bench.session.confirmed == []


def test_request_for_the_candidate_allows_the_lock(bench):
    bench.see(proposal)

    assert bench.request().confirmation_left_ns == CONFIRM_LIMIT_NS
    assert bench.see(proposal, 2).confirmation_left_ns == CONFIRM_LIMIT_NS - SCAN_PERIOD_NS
    seen = bench.confirm()

    assert seen.status == pb.TARGET_STATUS_LOCKED
    assert not seen.HasField("confirmation_left_ns")


def test_request_for_another_candidate_opens_nothing(bench):
    bench.see(proposal)

    assert not bench.request("other").HasField("confirmation_left_ns")
    bench.confirm("other")
    bench.confirm()

    assert bench.session.confirmed == []


def test_expired_request_does_not_end_the_watch(bench):
    bench.see(proposal)
    bench.request()
    requested_ns = bench.now_ns

    bench.scan_until(requested_ns + CONFIRM_LIMIT_NS + 2 * SCAN_PERIOD_NS, first_sequence=2)

    assert bench.confirm().status == pb.TARGET_STATUS_AWAITING_CONFIRMATION
    assert not bench.call.is_ended
    assert bench.request().confirmation_left_ns == CONFIRM_LIMIT_NS


def test_withdrawn_request_keeps_the_candidate(bench):
    bench.see(proposal)
    bench.request()

    seen = bench.withdraw()

    assert seen.candidate_id == "abc"
    assert not seen.HasField("confirmation_left_ns")
    assert bench.confirm().status == pb.TARGET_STATUS_AWAITING_CONFIRMATION


def test_end_of_the_candidate_ends_its_request(bench):
    bench.see(proposal)
    bench.request()

    assert bench.see(nobody, 2).search_state == pb.SEARCH_STATE_NOBODY
    assert not bench.see(proposal, 3).HasField("confirmation_left_ns")


def test_call_limit_counts_from_the_lock(bench):
    bench.session.on_scan = nobody
    bench.scan_until(CREATED_NS + CONFIRM_LIMIT_NS, first_sequence=1)
    bench.see(proposal, 10_000)
    bench.request()
    bench.confirm()
    locked_ns = bench.now_ns
    bench.session.on_scan = locked

    bench.scan_until(locked_ns + CALL_LIMIT_NS, first_sequence=10_001)
    assert bench.call.expire(locked_ns + CALL_LIMIT_NS - 1) is None

    expired = bench.call.expire(locked_ns + CALL_LIMIT_NS)
    assert expired.observation.policy_expiry == pb.POLICY_EXPIRY_CALL_LIMIT


def test_every_reply_while_searching_has_a_search_state(bench):
    bench.see(nobody)

    replies = [bench.scan(1).observation, bench.request(), bench.withdraw(), bench.confirm()]

    assert [seen.search_state for seen in replies] == [pb.SEARCH_STATE_NOBODY] * 4


def test_search_without_a_state_is_a_defect_of_the_core(bench):
    with pytest.raises(ValueError, match="search state"):
        bench.see(lambda _frame: TargetObservation(TargetStatus.ACQUIRING))


def test_lock_and_end_are_logged(bench, caplog):
    with caplog.at_level("INFO"):
        bench.see(proposal)
        bench.request()
        bench.confirm()
        bench.see(locked, 2)
        bench.see(lambda _frame: TargetObservation(TargetStatus.LOST), 3)
        bench.call.close()

    messages = [record.getMessage() for record in caplog.records]
    assert messages == [
        "robot nuusku: the target abc is locked",
        "robot nuusku: the call ended with LOST",
    ]


def test_expiry_is_logged_with_its_reason(bench, caplog):
    with caplog.at_level("INFO"):
        bench.call.expire(bench.now_ns + STALE_TIMEOUT_NS)
        bench.call.close()

    assert [record.getMessage() for record in caplog.records] == [
        "robot nuusku: the call ended with STALE"
    ]


def test_call_that_the_client_leaves_is_logged(bench, caplog):
    with caplog.at_level("INFO"):
        bench.call.close()
        bench.call.close()

    assert [record.getMessage() for record in caplog.records] == [
        "robot nuusku: the call closed with no terminal observation"
    ]


def checker(watch=None):
    opened = ClientEventChecker()
    opened.check(pb.ClientEvent(request_id=1, acquire=acquire(watch)))
    return opened


REQUEST = {"request_confirmation": pb.RequestConfirmation(candidate_id="abc")}
WITHDRAWAL = {"withdraw_confirmation": pb.WithdrawConfirmation()}


@pytest.mark.parametrize("payload", [REQUEST, WITHDRAWAL])
def test_checker_takes_the_watch_events_only_in_a_watch(payload):
    event = pb.ClientEvent(request_id=2, **payload)
    checker(pb.ParkedWatch(parked_place_id="stop-1")).check(event)

    with pytest.raises(CallRefusedError) as refused:
        checker().check(event)
    assert refused.value.code is grpc.StatusCode.FAILED_PRECONDITION


@pytest.mark.parametrize("watch", [pb.ParkedWatch(), pb.ParkedWatch(parked_place_id="")])
def test_checker_refuses_a_watch_without_a_place(watch):
    with pytest.raises(CallRefusedError) as refused:
        checker(watch)
    assert refused.value.code is grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize(
    "request_event", [pb.RequestConfirmation(), pb.RequestConfirmation(candidate_id="")]
)
def test_checker_refuses_a_request_without_a_candidate(request_event):
    event = pb.ClientEvent(request_id=2, request_confirmation=request_event)
    with pytest.raises(CallRefusedError) as refused:
        checker(pb.ParkedWatch(parked_place_id="stop-1")).check(event)
    assert refused.value.code is grpc.StatusCode.INVALID_ARGUMENT
