"""Times of the scans and the answers of one call, for its log lines."""

from nuuops_perception.model.position_source import PositionSource
from nuuops_perception.rpc.core_answer import CoreAnswer
from nuuops_perception.rpc.limits import NANOSECONDS_PER_MILLISECOND
from nuuops_perception.rpc.received_scan import ReceivedScan

# Two scan periods of the laser. The slowest core job of a measured run at normal load took
# 167 ms, so a line for each scan means that the server is overloaded.
SLOW_ANSWER_NS = 200 * NANOSECONDS_PER_MILLISECOND


def _ms(duration_ns: int) -> int:
    return duration_ns // NANOSECONDS_PER_MILLISECOND


def _describe_receipt(scan: ReceivedScan) -> str:
    return (
        f"came {_ms(scan.reply_gap_ns)} ms after the last reply, "
        f"{scan.skipped_count} skipped before it, age at send {_ms(scan.age_at_send_ns)} ms"
    )


class ScanTiming:
    """Shows in which step a slow answer lost its time, and what was open at the end of a call.

    All times must come from the same clock. For each scan the owner calls received(),
    answered() and sent(), in this order. The call has at most one scan in progress.
    """

    def __init__(self, opened_ns: int) -> None:
        self._answered_count = 0
        self._slowest_ns = 0
        self._last_sent_ns = opened_ns
        self._last_sequence: int | None = None
        # The scan in progress, from its receipt until its answer is sent.
        self._scan: ReceivedScan | None = None
        self._answer: CoreAnswer | None = None
        self._answered_ns = 0
        self._is_replaced = False
        # The scan of the last sent answer with a measured position.
        self._measured_scan: ReceivedScan | None = None
        self._measured_sent_ns = 0

    def received(self, *, sequence: int, receipt_ns: int, age_at_send_ns: int) -> None:
        """Note a new scan. Its sequence must be higher than the one before."""
        last = self._last_sequence
        self._last_sequence = sequence
        self._scan = ReceivedScan(
            sequence=sequence,
            receipt_ns=receipt_ns,
            age_at_send_ns=age_at_send_ns,
            reply_gap_ns=receipt_ns - self._last_sent_ns,
            skipped_count=0 if last is None else sequence - last - 1,
        )
        self._answer = None
        self._is_replaced = False

    def answered(self, answer: CoreAnswer, now_ns: int) -> None:
        """Note the answer of the core to the received scan. The call got it at now_ns."""
        self._answered_count += 1
        self._slowest_ns = max(self._slowest_ns, answer.processing_ns)
        self._answer = answer
        self._answered_ns = now_ns

    def replaced(self) -> None:
        """Note that a limit ended the call, so the client does not get the last answer."""
        self._is_replaced = True

    def sent(self, now_ns: int) -> str | None:
        """Note a sent reply. Return the log text of a slow scan answer."""
        self._last_sent_ns = now_ns
        scan, answer = self._scan, self._answer
        # The reply to another event, or a limit that ended the call during the core job.
        if scan is None or answer is None:
            return None

        self._scan = None
        is_measured = answer.observation.position_source is PositionSource.MEASURED
        if is_measured and not self._is_replaced:
            self._measured_scan = scan
            self._measured_sent_ns = now_ns

        total_ns = now_ns - scan.receipt_ns
        if total_ns < SLOW_ANSWER_NS:
            return None
        return (
            f"slow answer to scan {scan.sequence}, {_ms(total_ns)} ms "
            f"{self._describe_steps(scan, answer, now_ns)}"
        )

    def end_details(self, now_ns: int) -> list[str]:
        """Return the log texts of the open scan and of the last measured answer."""
        details = []
        scan = self._scan
        if scan is not None:
            open_ms = _ms(now_ns - scan.receipt_ns)
            if self._answer is None:
                details.append(
                    f"scan {scan.sequence} has no answer from the core after {open_ms} ms: "
                    f"{_describe_receipt(scan)}"
                )
            else:
                details.append(
                    f"the answer to scan {scan.sequence} was not sent after {open_ms} ms "
                    f"{self._describe_steps(scan, self._answer, now_ns)}"
                )

        measured = self._measured_scan
        if measured is not None:
            details.append(
                f"the last MEASURED answer was for scan {measured.sequence}, "
                f"measured {_ms(measured.measured_ago_ns(now_ns))} ms ago "
                f"and sent {_ms(now_ns - self._measured_sent_ns)} ms ago"
            )
        return details

    def summary(self, now_ns: int) -> str:
        parts = [f"answered scans: {self._answered_count}"]
        if self._answered_count:
            parts.append(f"slowest {_ms(self._slowest_ns)} ms")
        if self._scan is not None and self._answer is None:
            waited_ms = _ms(now_ns - self._scan.receipt_ns)
            parts.append(f"one without an answer after {waited_ms} ms")
        return ", ".join(parts)

    def _describe_steps(self, scan: ReceivedScan, answer: CoreAnswer, now_ns: int) -> str:
        return (
            f"({self._describe_outcome(answer)}): {_describe_receipt(scan)}; "
            f"start wait {_ms(answer.started_ns - answer.receipt_ns)} ms, "
            f"core {_ms(answer.processing_ns)} ms "
            f"with detection {_ms(answer.detection_ns)} ms, "
            f"loop wait {_ms(self._answered_ns - answer.ended_ns)} ms, "
            f"send {_ms(now_ns - self._answered_ns)} ms"
        )

    def _describe_outcome(self, answer: CoreAnswer) -> str:
        if self._is_replaced:
            return "replaced by the end of the call"

        observation = answer.observation
        source = observation.position_source
        if source is None:
            return f"{observation.status.name}, no position"
        if source is PositionSource.PREDICTED and observation.measurement_age_ns is not None:
            age_ms = _ms(observation.measurement_age_ns)
            return f"{observation.status.name}, PREDICTED from a scan {age_ms} ms before"
        return f"{observation.status.name}, {source.name}"
