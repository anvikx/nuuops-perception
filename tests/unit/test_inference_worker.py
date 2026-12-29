"""The worker must run the core on one thread and must say when an ended call still uses it.

Events hold a job at a known point, so no test waits for a duration.
"""

import logging
import threading

import pytest

from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.rpc.core_answer import CoreAnswer
from nuuops_perception.rpc.inference_worker import InferenceWorker

WAIT_S = 10
CORE_FAULT = "detector state 42"
LATE_ANSWER = CoreAnswer(
    TargetObservation(TargetStatus.ACQUIRING),
    receipt_ns=1_000_000,
    started_ns=8_000_000,
    ended_ns=349_000_000,
    detection_ns=330_000_000,
)


class HeldJob:
    """A job that reports its start and then waits for the test."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.error = None

    def __call__(self):
        self.started.set()
        assert self.release.wait(WAIT_S), "the test did not release the job"
        if self.error is not None:
            raise self.error
        return LATE_ANSWER


@pytest.fixture
def worker():
    made = InferenceWorker()
    yield made
    made.shutdown()


@pytest.fixture
def held(worker):
    """A job that runs on the worker until the test releases it."""
    job = HeldJob()
    running = worker.start(job)
    assert job.started.wait(WAIT_S)
    yield job, running
    job.release.set()


def test_jobs_run_on_the_one_inference_thread(worker):
    names = {worker.start(lambda: threading.current_thread().name).result(WAIT_S) for _ in "ab"}

    assert len(names) == 1
    assert names.pop().startswith("inference")
    assert worker.is_ready()


def test_job_that_runs_after_its_call_ended_makes_the_worker_not_ready(worker, held):
    job, running = held

    worker.settle(running)
    assert not worker.is_ready()

    job.release.set()
    running.result(WAIT_S)
    assert worker.is_ready()


def test_finished_job_leaves_the_worker_ready(worker):
    running = worker.start(lambda: None)
    running.result(WAIT_S)

    worker.settle(running)

    assert worker.is_ready()


def test_job_that_has_not_started_is_dropped_when_its_call_ends(worker, held):
    ran = []
    queued = worker.start(lambda: ran.append("queued"))

    worker.settle(queued)

    assert queued.cancelled()
    assert worker.is_ready()
    job, running = held
    job.release.set()
    running.result(WAIT_S)
    # The worker thread is free now, so a dropped job would have run before this one.
    worker.start(lambda: None).result(WAIT_S)
    assert ran == []


@pytest.mark.usefixtures("held")
def test_shutdown_drops_the_queued_jobs(worker):
    queued = worker.start(lambda: None)

    worker.shutdown()

    assert queued.cancelled()


def test_job_that_runs_after_its_call_ended_is_reported(worker, held, caplog):
    """New calls are refused in that time, and the operator must see the reason."""
    _, running = held

    with caplog.at_level(logging.WARNING):
        worker.settle(running)

    assert "still runs" in caplog.text


def test_failure_of_a_job_that_runs_after_its_call_ended_is_logged(worker, held, caplog):
    """No call waits for the job, so only the log can show the failure."""
    job, running = held
    job.error = RuntimeError(CORE_FAULT)
    worker.settle(running)

    job.release.set()
    # The one thread reports the failure before it takes the next job.
    worker.start(lambda: None).result(WAIT_S)

    assert CORE_FAULT in caplog.text


def test_times_of_a_job_that_runs_after_its_call_ended_are_logged(worker, held, caplog):
    """The call logged its end before the job did, so only this line can show the core time."""
    job, running = held

    with caplog.at_level(logging.INFO):
        worker.settle(running)
        job.release.set()
        worker.start(lambda: None).result(WAIT_S)

    assert [record.getMessage() for record in caplog.records][1:] == [
        "the core job of an ended call took 341 ms, detection 330 ms, after a wait of 7 ms"
    ]
