"""Result of the leg shape checks."""

from enum import StrEnum


class SegmentVerdict(StrEnum):
    """LEG, or the first check that failed. Later checks did not run."""

    LEG = "LEG"
    TOO_FEW_POINTS = "TOO_FEW_POINTS"
    TOO_MANY_POINTS = "TOO_MANY_POINTS"
    TOO_NARROW = "TOO_NARROW"
    TOO_WIDE = "TOO_WIDE"
    TOO_FLAT = "TOO_FLAT"
    TOO_DEEP = "TOO_DEEP"
