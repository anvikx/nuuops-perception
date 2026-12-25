"""Time limits of one call."""

from nuuops_perception.rpc.call_expiry import CallExpiry
from nuuops_perception.rpc.call_kind import CallKind
from nuuops_perception.rpc.limits import (
    CALL_LIMIT_NS,
    CONFIRM_LIMIT_NS,
    LOCK_LIMIT_NS,
    OPEN_LIMIT_NS,
    STUCK_CORE_LIMIT_NS,
)


class CallDeadlines:
    """Tracks the limits of one call on the monotonic clock of the server.

    The scan freshness deadline is a mirror of the deadline of the core, so that the
    adapter can end the call while the core is busy with a scan. It moves only for a scan
    whose sequence and stream time both increased: a repeated or reordered scan is no new
    measurement. No time of the client clock is compared with the server clock. The
    client sends only a duration (the age of the scan at send).

    A watch before the lock can wait for a slow core, because it controls no robot motion. So
    its STALE limit does not count the age of a scan. It counts the time in which the call
    waits for a new scan. While the core works, that time stops and STUCK_CORE_LIMIT_NS counts
    instead. The core drops the candidate of an old scan. The lock starts the freshness
    deadline of the last scan again.

    A watch has no other limit until the lock. Its call limit counts from the lock, and its
    time to confirm is not a limit of the call (see ConfirmationRequest).

    A reached limit is final. Each change takes the time of its event, and a change at or
    after a reached limit has no effect, so a late check cannot lose the reason of the
    end. A change does not report that it had no effect: the caller reads expiry after
    it. All times must come from the same clock and must not decrease.
    """

    def __init__(self, created_ns: int) -> None:
        self._deadlines_ns: dict[CallExpiry, int] = {
            CallExpiry.OPEN: created_ns + OPEN_LIMIT_NS,
            CallExpiry.CALL_LIMIT: created_ns + CALL_LIMIT_NS,
        }
        self._stale_timeout_ns: int | None = None
        # The end of the freshness of the last scan. A watch uses it only from the lock on.
        self._fresh_until_ns = 0
        # The rest of the wait for a scan while the core works. Only a watch before the lock
        # has it.
        self._scan_wait_left_ns: int | None = None
        self._last_scan: tuple[int, int] | None = None
        # Proposals stop at the lock or at the limit to lock, so the time for new entries
        # has a bound.
        self._first_proposed_ns: dict[str, int] = {}
        self._is_locked = False
        self._kind = CallKind.ATTEMPT

    def opened(self, now_ns: int, stale_timeout_ns: int, kind: CallKind = CallKind.ATTEMPT) -> None:
        """Start the freshness clock at the accepted AcquireTarget.

        An attempt also starts the limit to lock. A watch stops the call limit until the lock.

        An AcquireTarget at or after the limit to open does not open the call.
        """
        if self.expiry(now_ns) is not None:
            return

        del self._deadlines_ns[CallExpiry.OPEN]
        self._stale_timeout_ns = stale_timeout_ns
        self._fresh_until_ns = now_ns + stale_timeout_ns
        self._deadlines_ns[CallExpiry.STALE] = self._fresh_until_ns
        self._kind = kind
        if kind is CallKind.WATCH:
            del self._deadlines_ns[CallExpiry.CALL_LIMIT]
        else:
            self._deadlines_ns[CallExpiry.ACQUISITION] = now_ns + LOCK_LIMIT_NS

    def accept_scan(
        self, *, sequence: int, elapsed_ns: int, age_at_send_ns: int, receipt_ns: int
    ) -> bool:
        """Return True and move the freshness deadline when the scan is a new measurement.

        A scan whose measurement was already too old at receipt moves the deadline into
        the past, so the next expiry check ends the call. In a watch before the lock, each
        new scan restarts the wait for a scan instead, also when it is too old. A scan that
        comes at or after a reached limit is not accepted.

        Raises:
            RuntimeError: The call is not open and no limit is reached.
        """
        if self.expiry(receipt_ns) is not None:
            return False

        if self._stale_timeout_ns is None:
            msg = "a scan needs an open call"
            raise RuntimeError(msg)

        if self._last_scan is not None:
            last_sequence, last_elapsed_ns = self._last_scan
            if sequence <= last_sequence or elapsed_ns <= last_elapsed_ns:
                return False

        self._last_scan = (sequence, elapsed_ns)
        self._fresh_until_ns = receipt_ns - age_at_send_ns + self._stale_timeout_ns
        self._deadlines_ns[CallExpiry.STALE] = (
            receipt_ns + self._stale_timeout_ns
            if self._is_watch_before_lock()
            else self._fresh_until_ns
        )
        return True

    def core_started(self, receipt_ns: int) -> None:
        """Stop the wait for a scan while the core works on the event of receipt_ns.

        This changes only a watch before the lock. The wait goes on at core_answered().
        """
        if self.expiry(receipt_ns) is not None or not self._is_watch_before_lock():
            return

        self._scan_wait_left_ns = self._deadlines_ns[CallExpiry.STALE] - receipt_ns
        self._deadlines_ns[CallExpiry.STALE] = receipt_ns + STUCK_CORE_LIMIT_NS

    def core_answered(self, now_ns: int) -> None:
        """Continue the wait for a scan that core_started() stopped."""
        if self.expiry(now_ns) is not None or self._scan_wait_left_ns is None:
            return

        self._deadlines_ns[CallExpiry.STALE] = now_ns + self._scan_wait_left_ns
        self._scan_wait_left_ns = None

    def proposed(self, candidate_id: str, now_ns: int) -> None:
        """Count the limit to confirm from the first proposal of this candidate.

        A watch has no such limit, so there the proposal changes nothing.

        A repeated observation does not restart it. A candidate that is proposed again
        keeps its first time, also when its proposal ended or another candidate came
        between, so a first proposal older than the limit ends the call at once.

        Raises:
            RuntimeError: The call is locked and no limit is reached. A locked call has
                no proposal, and a silent one would end it with the limit to confirm.
        """
        if self.expiry(now_ns) is not None:
            return

        if self._is_locked:
            msg = "a locked call has no proposal"
            raise RuntimeError(msg)

        if self._kind is CallKind.WATCH:
            return

        first_proposed_ns = self._first_proposed_ns.setdefault(candidate_id, now_ns)
        self._deadlines_ns[CallExpiry.CONFIRMATION] = first_proposed_ns + CONFIRM_LIMIT_NS

    def proposal_ended(self, now_ns: int) -> None:
        """Stop the limit to confirm. The limit to lock continues."""
        if self.expiry(now_ns) is not None:
            return

        self._deadlines_ns.pop(CallExpiry.CONFIRMATION, None)

    def locked(self, now_ns: int) -> None:
        """Stop the limits to lock and to confirm. Freshness and the call limit continue.

        The first lock of a watch starts its call limit and the freshness deadline of its
        last scan. A repeat does not extend them.
        """
        if self.expiry(now_ns) is not None:
            return

        self._deadlines_ns.pop(CallExpiry.CONFIRMATION, None)
        self._deadlines_ns.pop(CallExpiry.ACQUISITION, None)
        if self._is_watch_before_lock():
            self._deadlines_ns[CallExpiry.CALL_LIMIT] = now_ns + CALL_LIMIT_NS
            self._deadlines_ns[CallExpiry.STALE] = self._fresh_until_ns
        self._is_locked = True

    def expiry(self, now_ns: int) -> CallExpiry | None:
        """Return the limit that ended the call, or None while all limits hold.

        The earliest reached deadline wins. At the same instant the order of CallExpiry
        decides, so missing scans are reported before a policy limit.
        """
        reached = [
            (deadline_ns, expiry.value, expiry)
            for expiry, deadline_ns in self._deadlines_ns.items()
            if now_ns >= deadline_ns
        ]
        if not reached:
            return None
        return min(reached)[2]

    def next_deadline_ns(self) -> int:
        """Return the time of the next check.

        The call limit gives one, or in a watch before the lock the STALE limit.
        """
        return min(self._deadlines_ns.values())

    def _is_watch_before_lock(self) -> bool:
        return self._kind is CallKind.WATCH and not self._is_locked
