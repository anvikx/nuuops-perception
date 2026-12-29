"""The log must show in which step a slow scan answer lost its time.

The clock is set by hand, and each step gets a different time, so a swapped step fails.
"""

from dataclasses import replace

import pytest
from test_track_call import POSE, SCAN_PERIOD_NS, STALE_TIMEOUT_NS, Bench, locked, proposal

from nuuops_perception.model.position_source import PositionSource
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.rpc.scan_timing import SLOW_ANSWER_NS
from nuuops_perception.wire.v1 import perception_pb2 as pb

MS = 1_000_000
CLIENT_GAP_MS = 12
AGE_AT_SEND_MS = 20
START_WAIT_MS = 7
CORE_MS = 341
DETECTION_MS = 330
LOOP_WAIT_MS = 5
SEND_MS = 3


class StepBench(Bench):
    """Runs the steps of one scan apart, so that a test can stop after each one."""

    def __init__(self, session):
        super().__init__(session)
        self.open()

    def after(self, duration_ms):
        self.now_ns += duration_ms * MS

    def begin_scan(self, sequence):
        frame = pb.ScanFrame(
            sequence=sequence,
            elapsed_ns=sequence * SCAN_PERIOD_NS,
            age_at_send_ns=AGE_AT_SEND_MS * MS,
            laser_pose=POSE,
        )
        self.request_id += 1
        self.after(CLIENT_GAP_MS)
        event = pb.ClientEvent(request_id=self.request_id, scan=frame)
        return self.call.begin(event, self.now_ns)

    def run(self, job, answer):
        def work(frame):
            self.after(CORE_MS)
            self.session.detection_ns = DETECTION_MS * MS
            return answer(frame)

        self.session.on_scan = work
        self.after(START_WAIT_MS)
        return job()

    def finish(self, core_answer):
        self.after(LOOP_WAIT_MS)
        return self.call.finish(core_answer, self.now_ns)

    def answer_slowly(self, sequence, answer):
        self.finish(self.run(self.begin_scan(sequence), answer))
        self.after(SEND_MS)
        self.call.sent(self.now_ns)


@pytest.fixture
def bench(session, caplog):
    made = StepBench(session)
    caplog.set_level("INFO")
    caplog.clear()
    return made


def logged(caplog):
    return [record.getMessage().removeprefix("robot nuusku: ") for record in caplog.records]


def predicted(frame):
    return replace(
        locked(frame), position_source=PositionSource.PREDICTED, measurement_age_ns=200 * MS
    )


def nobody(_frame):
    return TargetObservation(TargetStatus.ACQUIRING)


STEPS = (
    "came 12 ms after the last reply, {skipped} skipped before it, age at send 20 ms; "
    "start wait 7 ms, core 341 ms with detection 330 ms, loop wait 5 ms, send 3 ms"
)


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        (locked, "LOCKED, MEASURED"),
        (predicted, "LOCKED, PREDICTED from a scan 200 ms before"),
        (nobody, "ACQUIRING, no position"),
    ],
)
def test_slow_answer_is_logged_with_the_time_of_each_step(bench, caplog, answer, outcome):
    bench.answer_slowly(1, answer)

    slow = [line for line in logged(caplog) if "slow" in line]
    assert slow == [f"slow answer to scan 1, 356 ms ({outcome}): {STEPS.format(skipped=0)}"]


def test_scans_that_the_client_skipped_are_counted(bench, caplog):
    bench.scan(1)
    bench.answer_slowly(5, locked)

    assert STEPS.format(skipped=3) in logged(caplog)[-1]


@pytest.mark.parametrize(("send_ns", "line_count"), [(SLOW_ANSWER_NS - 1, 0), (SLOW_ANSWER_NS, 1)])
def test_only_an_answer_at_the_limit_is_logged(bench, caplog, send_ns, line_count):
    """A line for each scan would hide the slow ones."""
    bench.session.on_scan = nobody
    bench.call.finish(bench.begin_scan(1)(), bench.now_ns)
    bench.now_ns += send_ns
    bench.call.sent(bench.now_ns)

    assert len(logged(caplog)) == line_count


def test_reply_to_another_event_is_not_a_scan_answer(bench, caplog):
    bench.scan(1)
    bench.after(CORE_MS)
    bench.send(interrupted=pb.StreamInterrupted(reason=pb.SCAN_INTERRUPT_REASON_SOURCE_LOST))

    assert not [line for line in logged(caplog) if "slow" in line]


def test_answer_that_a_limit_replaced_is_not_called_measured(bench, caplog):
    core_answer = bench.run(bench.begin_scan(1), proposal)
    bench.now_ns += STALE_TIMEOUT_NS
    bench.finish(core_answer)
    bench.call.sent(bench.now_ns)
    bench.call.close()

    lines = logged(caplog)
    assert next(line for line in lines if "slow" in line).startswith(
        "slow answer to scan 1, 853 ms (replaced by the end of the call): "
    )
    assert not [line for line in lines if "MEASURED" in line]


def test_end_during_a_core_job_shows_the_open_scan_and_the_last_measurement(bench, caplog):
    """The client ends the call by the age of its position, so the log must show that age."""
    bench.answer_slowly(1, locked)
    bench.begin_scan(3)
    bench.after(150)
    caplog.clear()

    bench.call.close()

    assert logged(caplog) == [
        "the call closed with no terminal observation",
        "scan 3 has no answer from the core after 150 ms: came 12 ms after the last reply, "
        "1 skipped before it, age at send 20 ms",
        "the last MEASURED answer was for scan 1, measured 538 ms ago and sent 162 ms ago",
        "answered scans: 1, slowest 341 ms, one without an answer after 150 ms",
    ]


def test_predicted_answer_does_not_renew_the_last_measurement(bench, caplog):
    bench.answer_slowly(1, locked)
    bench.answer_slowly(2, predicted)
    caplog.clear()

    bench.call.close()

    # 368 ms is the client gap and the four steps of scan 2.
    assert (
        "the last MEASURED answer was for scan 1, measured 744 ms ago and sent 368 ms ago"
        in logged(caplog)
    )


def test_end_during_a_send_shows_the_steps_of_the_answer(bench, caplog):
    bench.finish(bench.run(bench.begin_scan(1), locked))
    bench.after(SEND_MS)
    caplog.clear()

    bench.call.close()

    assert logged(caplog)[1] == (
        "the answer to scan 1 was not sent after 356 ms (LOCKED, MEASURED): "
        + STEPS.format(skipped=0)
    )
    assert not [line for line in logged(caplog) if "last MEASURED" in line]
