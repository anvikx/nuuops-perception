"""Port for tracking one target."""

from typing import Protocol

from nuuops_perception.model.person_candidate import PersonCandidate


class TargetTracker(Protocol):
    def advance(
        self, candidates: tuple[PersonCandidate, ...], elapsed_ns: int
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Match one scan to the target.

        Returns the position in mm and velocity in mm/s of a measured match, never of a
        prediction alone, or None when no candidate matches. Of several matches that are one
        object, the one nearest to the prediction is used.

        Raises:
            AmbiguousMatch: The matches are more than one object.
        """

    def predict(self, elapsed_ns: int) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return the expected position in mm and velocity in mm/s without new evidence.

        A prediction does not change the target. elapsed_ns is not before the last match.
        """
