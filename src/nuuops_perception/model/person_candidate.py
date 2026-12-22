"""One possible person in a scan."""

from collections.abc import Sequence
from dataclasses import dataclass

LEGS_PER_TRIANGLE = 3


@dataclass(frozen=True, slots=True)
class PersonCandidate:
    """Midpoint of a leg pair in map millimetres.

    leg_ids tell which candidates of the same scan use the same leg. They have no meaning in
    another scan.
    """

    position_mm: tuple[float, float]
    leg_ids: tuple[int, int]


def are_one_object(
    selected: Sequence[PersonCandidate], candidates: Sequence[PersonCandidate]
) -> bool:
    """Return whether the selected candidates of a scan are one object.

    A single one is. Several are if each two of them share a leg, and if this also holds for
    each other candidate of the scan that uses one of their legs. Two people side by side form
    an extra pair from their inner legs. The second rule finds the other person even when only
    one person and the extra pair are selected.
    """
    if len(selected) <= 1:
        return bool(selected)

    selected_legs = {leg_id for candidate in selected for leg_id in candidate.leg_ids}
    legs = [
        frozenset(candidate.leg_ids)
        for candidate in candidates
        if not selected_legs.isdisjoint(candidate.leg_ids)
    ]
    # Leg pairs that all overlap have one leg in common or are the pairs of only three legs.
    # This avoids a comparison of each two pairs, which is slow in a cluttered scan.
    return bool(frozenset.intersection(*legs)) or len(frozenset.union(*legs)) <= LEGS_PER_TRIANGLE
