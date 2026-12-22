"""What the session did with one scan."""

from enum import StrEnum


class ScanOutcome(StrEnum):
    """IGNORED: another stream or out of order. EXPIRED: too old before or after detection.

    PROCESSED covers a lost and an ambiguous target. FAILED means that an exception was raised.
    """

    PROCESSED = "PROCESSED"
    IGNORED = "IGNORED"
    EXPIRED = "EXPIRED"
    FAILED = "FAILED"
