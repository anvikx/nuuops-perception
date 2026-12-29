"""The one thread that runs the perception core."""

import logging
from concurrent.futures import Future, ThreadPoolExecutor

from nuuops_perception.rpc.core_answer import CoreAnswer
from nuuops_perception.rpc.limits import NANOSECONDS_PER_MILLISECOND
from nuuops_perception.rpc.track_call import CoreJob

_LOG = logging.getLogger(__name__)


def _log_late_end(ended: Future[CoreAnswer]) -> None:
    error = ended.exception()
    if error is not None:
        _LOG.error("a core job failed after its call ended", exc_info=error)
        return

    answer = ended.result()
    _LOG.info(
        "the core job of an ended call took %d ms, detection %d ms, after a wait of %d ms",
        answer.processing_ns // NANOSECONDS_PER_MILLISECOND,
        answer.detection_ns // NANOSECONDS_PER_MILLISECOND,
        (answer.started_ns - answer.receipt_ns) // NANOSECONDS_PER_MILLISECOND,
    )


class InferenceWorker:
    """Runs the core jobs of all calls on one thread, in the order of their start.

    One thread keeps one owner for each session and keeps the event loop free. A call
    has one job at a time, so the queue holds at most one job for each robot.

    A job that still runs when its call ends cannot be stopped. Until it returns, the
    worker is not ready, and the service must refuse new calls: a free robot slot does
    not mean a free worker. Only the event loop thread calls this class.
    """

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        self._abandoned: list[Future[CoreAnswer]] = []

    def is_ready(self) -> bool:
        """Return False while a job of an ended call still runs."""
        self._abandoned = [job for job in self._abandoned if not job.done()]
        return not self._abandoned

    def start(self, job: CoreJob) -> Future[CoreAnswer]:
        """Queue the job. The caller must give the result to settle() when it stops waiting."""
        return self._executor.submit(job)

    def settle(self, running: Future[CoreAnswer]) -> None:
        """Drop a job that has not started, and remember one that still runs."""
        if running.cancel() or running.done():
            return

        _LOG.warning("a core job still runs after its call ended, so new calls are refused")
        self._abandoned.append(running)
        # No call waits for this job, so only the log can show its failure or its times.
        running.add_done_callback(_log_late_end)

    def shutdown(self) -> None:
        """Drop the queued jobs and let the thread end after the job that runs."""
        self._executor.shutdown(wait=False, cancel_futures=True)
