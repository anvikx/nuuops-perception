"""Port for tracking one target."""

from typing import Protocol

from nuuops_perception.model.person_candidate import PersonCandidate


class TargetTracker(Protocol):
    def advance(
        self, candidates: tuple[PersonCandidate, ...], elapsed_ns: int
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Match one scan to the target.

        Returns the position in mm and velocity in mm/s of a measured match, never of a
        prediction alone, or None when no candidate matches.

        Raises:
            AmbiguousMatch: Another person is too near to the target to tell them apart.
        """

    def predict(self, elapsed_ns: int) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the expected position in mm and velocity in mm/s without new evidence.

        A prediction does not change the target. elapsed_ns is not before the last match.
        """
