"""Bounded history of scan diagnostics."""

from collections import deque
from collections.abc import Callable
from time import perf_counter_ns

from nuuops_perception.model.diagnostics.association_diagnostic import AssociationDiagnostic
from nuuops_perception.model.diagnostics.detection_diagnostic import DetectionDiagnostic
from nuuops_perception.model.diagnostics.diagnostic_frame import DiagnosticFrame
from nuuops_perception.model.diagnostics.scan_outcome import ScanOutcome
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.validation import check_int

# Ten seconds at the expected 10 scans per second.
DEFAULT_CAPACITY = 100
MAX_CAPACITY = 1000
MAX_ERROR_LENGTH = 500


def _describe_error(error: Exception) -> str:
    # The exception itself would keep its traceback, and with it the scan, in memory.
    return f"{type(error).__name__}: {error}"[:MAX_ERROR_LENGTH]


class DiagnosticRecorder:
    """Keep the newest frames of one session. Not thread safe: use it from the session owner.

    timer_ns measures the processing time only. It is separate from the session clock, so
    diagnostics cannot influence expiry.

    Raises:
        TypeError: capacity is not an int.
        ValueError: capacity is out of range.
    """

    def __init__(
        self,
        *,
        capacity: int = DEFAULT_CAPACITY,
        timer_ns: Callable[[], int] = perf_counter_ns,
    ) -> None:
        check_int("capacity", capacity, 1, MAX_CAPACITY)

        self._frames: deque[DiagnosticFrame] = deque(maxlen=capacity)
        self._timer_ns = timer_ns
        self._evicted_count = 0
        self._started_ns: int | None = None
        self._detection: DetectionDiagnostic | None = None
        self._association: AssociationDiagnostic | None = None
        self._record_error: str | None = None

    @property
    def frames(self) -> tuple[DiagnosticFrame, ...]:
        """Snapshot of the retained frames, oldest first."""
        return tuple(self._frames)

    @property
    def latest(self) -> DiagnosticFrame | None:
        return self._frames[-1] if self._frames else None

    @property
    def evicted_count(self) -> int:
        """Number of frames that newer ones replaced."""
        return self._evicted_count

    def begin_scan(self) -> None:
        """Start a frame. Drop the results of a scan that did not finish."""
        self._detection = None
        self._association = None
        self._record_error = None
        self._started_ns = self._build_safely(self._timer_ns)

    def record_detection(self, build: Callable[[], DetectionDiagnostic]) -> None:
        self._detection = self._build_safely(build)

    def record_association(self, build: Callable[[], AssociationDiagnostic]) -> None:
        self._association = self._build_safely(build)

    def finish_scan(
        self,
        frame: ScanFrame,
        *,
        age_ns: int,
        outcome: ScanOutcome,
        observation: TargetObservation,
        error: Exception | None = None,
    ) -> None:
        """Retain the frame. The oldest one is dropped when the capacity is reached."""
        # Measured first, because a failed timer sets the record error of this frame.
        processing_ns = self._build_safely(self._measure_ns)

        if len(self._frames) == self._frames.maxlen:
            self._evicted_count += 1

        self._frames.append(
            DiagnosticFrame(
                stream_id=frame.stream_id,
                sequence=frame.sequence,
                elapsed_ns=frame.elapsed_ns,
                age_ns=age_ns,
                point_count=len(frame.points_mm),
                outcome=outcome,
                observation=observation,
                detection=self._detection,
                association=self._association,
                processing_ns=processing_ns,
                error=None if error is None else _describe_error(error),
                record_error=self._record_error,
            )
        )

    def _measure_ns(self) -> int | None:
        if self._started_ns is None:
            return None
        return self._timer_ns() - self._started_ns

    def _build_safely[T](self, build: Callable[[], T]) -> T | None:
        try:
            return build()
        # An error here is a defect in the diagnostics. The caller would treat it as a tracking
        # failure and drop the target, so report it in the frame instead.
        except Exception as error:  # noqa: BLE001
            self._record_error = self._record_error or _describe_error(error)
            return None
