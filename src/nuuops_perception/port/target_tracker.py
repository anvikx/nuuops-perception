"""Port for tracking one target."""

from typing import Protocol


class TargetTracker(Protocol):
    def advance(
        self, candidates_mm: tuple[tuple[float, float], ...], elapsed_ns: int
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Match one scan to the target.

        Returns the position in mm and velocity in mm/s of a measured match, never of a
        prediction alone, or None when no candidate matches.

        Raises:
            AmbiguousMatch: More than one candidate matches.
        """
