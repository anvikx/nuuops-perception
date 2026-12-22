"""A false or silently dropped candidate can lock the wrong target, so both must fail here."""

import math
import random

import pytest

from nuuops_perception.detection.leg_pair_detector import LegPairDetector
from nuuops_perception.model.scan_frame import ScanFrame

LEG_OFFSETS = ((-40, 10), (-20, -8), (0, -12), (20, -8), (40, 10))
# The mean of LEG_OFFSETS. The detector places a leg at the mean of its points.
CENTRE_BIAS_Y = -1.6
ROUNDING_MM = 1.0


def make_leg(x, y, angle=0.0):
    cos, sin = math.cos(angle), math.sin(angle)
    return [
        (round(x + dx * cos - dy * sin), round(y + dx * sin + dy * cos)) for dx, dy in LEG_OFFSETS
    ]


def make_pair(x, y, angle=0.0):
    half_x, half_y = 120 * math.cos(angle), 120 * math.sin(angle)
    return make_leg(x - half_x, y - half_y, angle) + make_leg(x + half_x, y + half_y, angle)


def detect(points):
    frame = ScanFrame(stream_id=1, sequence=1, elapsed_ns=1, points_mm=tuple(points))
    return LegPairDetector().detect(frame)


def assert_midpoints(actual, expected):
    assert len(actual) == len(expected)
    for found, wanted in zip(actual, expected, strict=True):
        assert found == pytest.approx(wanted, abs=ROUNDING_MM)


@pytest.mark.parametrize(("x", "y"), [(2000, 500), (-3000, -1500), (0, 0)])
def test_finds_pair(x, y):
    assert_midpoints(detect(make_pair(x, y)), [(x, y + CENTRE_BIAS_Y)])


@pytest.mark.parametrize("degrees", [30, 90, 135, 180, 270])
def test_finds_rotated_pair(degrees):
    angle = math.radians(degrees)
    expected = (-1000 - CENTRE_BIAS_Y * math.sin(angle), 2000 + CENTRE_BIAS_Y * math.cos(angle))

    assert_midpoints(detect(make_pair(-1000, 2000, angle)), [expected])


def test_follows_moving_pair():
    for x in range(-600, 601, 300):
        assert_midpoints(detect(make_pair(x, 2500)), [(x, 2500 + CENTRE_BIAS_Y)])


def test_reversed_beam_order():
    points = make_pair(500, 700)

    assert_midpoints(detect(points[::-1]), detect(points))


def test_returns_all_pairs_in_order():
    points = make_pair(3000, 0) + make_pair(-3000, 0)

    assert_midpoints(detect(points), [(-3000, CENTRE_BIAS_Y), (3000, CENTRE_BIAS_Y)])


def test_keeps_every_pair_of_a_shared_leg():
    # Three legs in a row. The outer two are too far apart, the middle one fits both.
    points = make_leg(0, 0) + make_leg(300, 0) + make_leg(600, 0)

    assert_midpoints(detect(points), [(150, CENTRE_BIAS_Y), (450, CENTRE_BIAS_Y)])


def test_keeps_pairs_with_equal_midpoint():
    # The two diagonals of four legs share a midpoint. One entry would hide a competitor.
    points = make_leg(0, 0) + make_leg(240, 0) + make_leg(0, 300) + make_leg(240, 300)

    found = detect(points)

    assert len(found) == 6
    middle = pytest.approx((120, 150 + CENTRE_BIAS_Y), abs=ROUNDING_MM)
    assert sum(candidate == middle for candidate in found) == 2


def test_repeated_points_do_not_add_candidates():
    pair = make_pair(1000, 1000)

    assert detect(pair + pair) == detect(pair)


@pytest.mark.parametrize(
    "points",
    [
        pytest.param([], id="empty"),
        pytest.param([(100, 100)], id="one-point"),
        pytest.param([(x, 0) for x in range(0, 2000, 500)], id="isolated-points"),
        pytest.param(make_leg(0, 0), id="single-leg"),
        pytest.param(make_leg(0, 0) + make_leg(900, 0), id="legs-too-far"),
        pytest.param(make_leg(0, 0) + make_leg(0, 85), id="legs-too-close"),
        pytest.param([(x, 2000) for x in range(-3000, 3000, 25)], id="long-wall"),
        pytest.param(
            [(x + dx, 2000) for x in (0, 240) for dx in range(-40, 41, 20)],
            id="flat-fragments",
        ),
        pytest.param([(x, 0) for x in (0, 20, 240, 260) for _ in range(5)], id="duplicates"),
        pytest.param([(x, y) for x in (0, 240) for y in (0, 30, 60) for _ in range(3)], id="lines"),
        pytest.param([(0, 0), (60, 60), (0, 0), (300, 0), (360, 60)], id="two-unique-points"),
        pytest.param([(x, y) for x in (0, 240) for y in (0, 0, 0)], id="one-unique-point"),
    ],
)
def test_no_candidate(points):
    assert detect(points) == ()


def test_sparse_random_noise():
    generator = random.Random(7)  # noqa: S311
    points = [
        (generator.randint(-20_000, 20_000), generator.randint(-20_000, 20_000))
        for _ in range(1000)
    ]

    assert detect(points) == ()


def test_dense_noise():
    # One segment far above the leg point limit must not reach the pairwise width calculation.
    points = [(x, y * 10) for x in range(0, 1000, 10) for y in range(2)]
    points += [(x, 2000 + x % 30) for x in range(100_000)]

    assert detect(points) == ()


def test_too_many_legs_is_an_error():
    points = [point for index in range(257) for point in make_leg(index * 1000, 0)]

    with pytest.raises(ValueError, match="257 leg segments"):
        detect(points)
