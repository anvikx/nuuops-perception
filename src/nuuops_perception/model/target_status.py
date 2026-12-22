"""Target lock lifecycle."""

from enum import StrEnum


class TargetStatus(StrEnum):
    """State of one target acquisition."""

    IDLE = "IDLE"
    ACQUIRING = "ACQUIRING"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    LOCKED = "LOCKED"
    LOST = "LOST"
    AMBIGUOUS = "AMBIGUOUS"
    STALE = "STALE"
