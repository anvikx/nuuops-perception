"""Result of person detection in one scan."""

from dataclasses import dataclass

from nuuops_perception.model.person_candidate import PersonCandidate


@dataclass(frozen=True, slots=True)
class DetectionDiagnostic:
    """The persons that the detector returned, and the best few that a limit refused.

    Both are in descending order of the score. The refused ones explain a missed person: they
    were below the score limit or too far from the laser.
    """

    candidates: tuple[PersonCandidate, ...]
    rejected: tuple[PersonCandidate, ...]
