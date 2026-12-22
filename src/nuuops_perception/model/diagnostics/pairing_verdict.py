"""Result of the leg spacing check."""

from enum import StrEnum


class PairingVerdict(StrEnum):
    """Only PAIRED legs give a person candidate."""

    PAIRED = "PAIRED"
    TOO_CLOSE = "TOO_CLOSE"
    TOO_FAR = "TOO_FAR"
