"""Evidence behind a target position."""

from enum import StrEnum


class PositionSource(StrEnum):
    """MEASURED: the processed scan shows the target. PREDICTED: it does not."""

    MEASURED = "MEASURED"
    PREDICTED = "PREDICTED"
