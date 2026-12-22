"""Candidates are one object only when the scan shows no separate pair of legs."""

import pytest

from nuuops_perception.model.person_candidate import PersonCandidate, are_one_object


def pairs(*leg_ids):
    return tuple(PersonCandidate((0.0, 0.0), ids) for ids in leg_ids)


@pytest.mark.parametrize(
    ("leg_ids", "expected"),
    [
        ((), False),
        (((0, 1),), True),
        (((0, 1), (1, 2)), True),
        (((0, 1), (1, 2), (0, 2)), True),
        (((0, 1), (0, 2), (0, 3)), True),
        (((0, 1), (2, 3)), False),
        (((0, 1), (1, 2), (2, 3)), False),
    ],
    ids=["none", "single", "shared", "triangle", "star", "separate", "bridge"],
)
def test_pairs_must_all_share_a_leg(leg_ids, expected):
    candidates = pairs(*leg_ids)

    assert are_one_object(candidates, candidates) is expected


def test_unselected_pair_shows_second_person():
    first, bridge, second = pairs((0, 1), (1, 2), (2, 3))

    assert not are_one_object((first, bridge), (first, bridge, second))


def test_unrelated_pair_is_ignored():
    first, second, elsewhere = pairs((0, 1), (1, 2), (7, 8))

    assert are_one_object((first, second), (first, second, elsewhere))
