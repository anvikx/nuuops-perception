"""Time that the operator has to confirm the candidate of a watch."""

from nuuops_perception.rpc.limits import CONFIRM_LIMIT_NS


class ConfirmationRequest:
    """Allows the lock of one candidate for a limited time.

    The end of a request does not end the watch, so this limit is not in CallDeadlines.
    All times must come from the same clock.
    """

    def __init__(self) -> None:
        self._shown_id: str | None = None
        self._deadline_ns: int | None = None

    def show(self, candidate_id: str | None) -> None:
        """Take the candidate of the last observation. A change ends the open request."""
        if candidate_id != self._shown_id:
            self._deadline_ns = None
        self._shown_id = candidate_id

    def open(self, candidate_id: str, now_ns: int) -> None:
        """Start the time to confirm the shown candidate.

        Another candidate opens nothing. A repeat does not extend an open request.
        """
        if candidate_id == self._shown_id and self.left_ns(now_ns) is None:
            self._deadline_ns = now_ns + CONFIRM_LIMIT_NS

    def withdraw(self) -> None:
        """End the open request. The candidate can get a new one."""
        self._deadline_ns = None

    def allows(self, candidate_id: str, now_ns: int) -> bool:
        return candidate_id == self._shown_id and self.left_ns(now_ns) is not None

    def left_ns(self, now_ns: int) -> int | None:
        """Return the time left to confirm, or None when no request is open."""
        if self._deadline_ns is None or now_ns >= self._deadline_ns:
            return None
        return self._deadline_ns - now_ns
