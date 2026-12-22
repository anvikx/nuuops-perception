"""A false or silently dropped candidate can lock the wrong target, so both must fail here."""

import math
import random

import pytest

from nuuops_perception.detection.leg_pair_detector import LegPairDetector
from nuuops_perception.model.diagnostics.pairing_verdict import PairingVerdict
from nuuops_perception.model.diagnostics.segment_verdict import SegmentVerdict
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
    return tuple(candidate.position_mm for candidate in LegPairDetector().detect(frame))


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


def test_pairs_identify_their_legs():
    # The row A B C D has the pairs AB, BC and CD. Only neighbours in the row share a leg.
    points = [point for x in (0, 300, 600, 900) for point in make_leg(x, 0)]
    frame = ScanFrame(stream_id=1, sequence=1, elapsed_ns=1, points_mm=tuple(points))

    first, bridge, last = (set(found.leg_ids) for found in LegPairDetector().detect(frame))

    assert len(first & bridge) == len(bridge & last) == 1
    assert not first & last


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


class DetectionProbe:
    """Keep the diagnostic of one scan."""

    def __init__(self):
        self.detection = None

    def record_detection(self, build):
        self.detection = build()


def diagnose(points):
    probe = DetectionProbe()
    frame = ScanFrame(stream_id=1, sequence=1, elapsed_ns=1, points_mm=tuple(points))
    candidates = tuple(candidate.position_mm for candidate in LegPairDetector(probe).detect(frame))
    return candidates, probe.detection


def test_diagnoses_accepted_leg():
    _, detection = diagnose(make_leg(1000, 500))

    (leg,) = detection.segments
    assert leg.verdict is SegmentVerdict.LEG
    assert leg.point_count == 5
    assert (leg.start_mm, leg.end_mm) == ((960.0, 510.0), (1040.0, 510.0))
    assert leg.width_mm == pytest.approx(80.0)
    assert leg.depth_mm == pytest.approx(22.0)
    assert leg.center_mm == pytest.approx((1000.0, 498.4))


@pytest.mark.parametrize(
    ("points", "verdict", "width_mm", "depth_mm"),
    [
        ([(0, 0), (60, 0)], SegmentVerdict.TOO_FEW_POINTS, None, None),
        ([(x, x % 2) for x in range(201)], SegmentVerdict.TOO_MANY_POINTS, None, None),
        ([(0, 0), (20, 10), (40, 0)], SegmentVerdict.TOO_NARROW, 40.0, None),
        ([(0, 0), (60, 30), (120, 60), (180, 30), (240, 0)], SegmentVerdict.TOO_WIDE, 240.0, None),
        ([(0, 0), (40, 5), (80, 0)], SegmentVerdict.TOO_FLAT, 80.0, 5.0),
        ([(0, 0), (20, 35), (40, 69), (60, 35), (80, 0)], SegmentVerdict.TOO_DEEP, 80.0, 69.0),
    ],
)
def test_diagnoses_rejected_segment(points, verdict, width_mm, depth_mm):
    candidates, detection = diagnose(points)

    (segment,) = detection.segments
    assert candidates == ()
    assert segment.verdict is verdict
    assert segment.center_mm is None
    assert segment.width_mm == (None if width_mm is None else pytest.approx(width_mm, abs=0.01))
    assert segment.depth_mm == (None if depth_mm is None else pytest.approx(depth_mm, abs=0.01))


def test_diagnoses_pairings():
    points = make_leg(0, 0) + make_leg(300, 0) + make_leg(600, 0) + make_leg(690, 85)

    candidates, detection = diagnose(points)

    spacings = {
        (pairing.first_mm[0], pairing.second_mm[0]): (pairing.verdict, round(pairing.spacing_mm))
        for pairing in detection.pairings
    }
    assert spacings == {
        (0.0, 300.0): (PairingVerdict.PAIRED, 300),
        (300.0, 600.0): (PairingVerdict.PAIRED, 300),
        (300.0, 690.0): (PairingVerdict.PAIRED, 399),
        (600.0, 690.0): (PairingVerdict.PAIRED, 124),
        (0.0, 600.0): (PairingVerdict.TOO_FAR, 600),
        (0.0, 690.0): (PairingVerdict.TOO_FAR, 695),
    }
    midpoints = [pairing.midpoint_mm for pairing in detection.pairings if pairing.midpoint_mm]
    assert sorted(midpoints) == list(candidates)


def test_diagnoses_close_legs():
    _, detection = diagnose(make_leg(0, 0) + make_leg(0, 85))

    (pairing,) = detection.pairings
    assert pairing.verdict is PairingVerdict.TOO_CLOSE
    assert pairing.spacing_mm == pytest.approx(85.0)
    assert pairing.midpoint_mm is None


def test_diagnoses_empty_scan():
    _, detection = diagnose([])

    assert detection.segments == detection.pairings == ()
    assert detection.segment_count == detection.pairing_count == 0


def test_diagnostics_are_bounded_per_scan():
    # 600 isolated points come first, so a plain cut would drop all the legs.
    points = [(x * 1000, 9000) for x in range(600)]
    points += [point for index in range(40) for point in make_leg(index * 200, 0)]

    candidates, detection = diagnose(points)

    assert detection.segment_count == 640
    assert len(detection.segments) == 512
    assert sum(item.verdict is SegmentVerdict.LEG for item in detection.segments) == 40
    assert detection.pairing_count == 780
    assert len(detection.pairings) == 256
    # Legs 200 mm apart pair with the next two legs: 39 + 38 candidates.
    assert len(candidates) == 77
    assert sum(item.verdict is PairingVerdict.PAIRED for item in detection.pairings) == 77


def test_diagnoses_scan_with_too_many_legs():
    probe = DetectionProbe()
    points = tuple(point for index in range(257) for point in make_leg(index * 1000, 0))

    with pytest.raises(ValueError, match="257 leg segments"):
        LegPairDetector(probe).detect(ScanFrame(1, 1, 1, points))

    assert probe.detection.segment_count == 257
    assert probe.detection.pairings == ()
