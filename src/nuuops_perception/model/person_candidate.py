"""One possible person in a scan."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PersonCandidate:
    """Centre of one person in map millimetres, and how sure the detector is, from 0 to 1."""

    position_mm: tuple[float, float]
    score: float
