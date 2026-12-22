"""Result of the association checks for one candidate."""

from enum import StrEnum


class MeasurementVerdict(StrEnum):
    """PLAUSIBLE, or the first check that failed."""

    PLAUSIBLE = "PLAUSIBLE"
    OUTSIDE_GATE = "OUTSIDE_GATE"
    JUMP_TOO_FAR = "JUMP_TOO_FAR"
