"""Processing times of the scans of one call, for its log line."""

from nuuops_perception.rpc.limits import NANOSECONDS_PER_MILLISECOND


class ScanTiming:
    """Shows if a call ended while the core was too slow for the scans.

    All times must come from the same clock.
    """

    def __init__(self) -> None:
        self._answered_count = 0
        self._slowest_ns = 0
        self._unanswered_since_ns: int | None = None

    def received(self, receipt_ns: int) -> None:
        """Note a new scan. The call has at most one scan without an answer."""
        self._unanswered_since_ns = receipt_ns

    def answered(self, processing_ns: int) -> None:
        """Note the time that the core used for the received scan."""
        self._answered_count += 1
        self._slowest_ns = max(self._slowest_ns, processing_ns)
        self._unanswered_since_ns = None

    def summary(self, now_ns: int) -> str:
        parts = [f"answered scans: {self._answered_count}"]
        if self._answered_count:
            parts.append(f"slowest {self._slowest_ns // NANOSECONDS_PER_MILLISECOND} ms")
        if self._unanswered_since_ns is not None:
            waited_ms = (now_ns - self._unanswered_since_ns) // NANOSECONDS_PER_MILLISECOND
            parts.append(f"one without an answer after {waited_ms} ms")
        return ", ".join(parts)
