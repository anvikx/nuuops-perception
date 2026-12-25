"""Time limit that ended a call."""

from enum import Enum


class CallExpiry(Enum):
    """The values are in the order that decides between two limits at the same instant."""

    # No AcquireTarget came in time. The call closes with DEADLINE_EXCEEDED.
    OPEN = 0
    # No fresh scan came in time, or in a watch before the lock the core did not answer in
    # time. The call ends with a terminal STALE observation.
    STALE = 1
    # The next three are policy limits. Each one ends the call with a terminal IDLE
    # observation that carries the matching PolicyExpiry.
    CALL_LIMIT = 2
    ACQUISITION = 3
    CONFIRMATION = 4
