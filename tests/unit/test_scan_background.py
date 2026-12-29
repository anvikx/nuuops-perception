"""The background must hide what stays in place, and nothing that arrives later."""

import pytest

from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.model.validation import INT32_MAX, INT32_MIN
from nuuops_perception.service.scan_background import PERSON_RADIUS_MM, ScanBackground

MS = 1_000_000
POSE = LaserPose(0, 0, 0.0)
CHAIR = (1000, 1000)
PERSON = (2000, 0)


def scan(elapsed_ms, *points_mm):
    return ScanFrame(1, elapsed_ms, elapsed_ms * MS, points_mm, POSE)


def learn(*scans, person_mm=None):
    """Learn from scans 100 ms apart. The first scan after them is the first to be filtered."""
    background = ScanBackground(len(scans) * 100 * MS)
    for index, points_mm in enumerate(scans):
        assert background.extract_foreground(scan(index * 100, *points_mm), person_mm) is None
    return background


def foreground(background, *points_mm):
    return background.extract_foreground(scan(100_000, *points_mm)).points_mm


def test_keeps_only_new_points():
    background = learn(*[[CHAIR]] * 10)

    frame = scan(1000, CHAIR, PERSON, (1010, 990))
    kept = background.extract_foreground(frame)

    assert kept.points_mm == (PERSON,)
    assert (kept.stream_id, kept.sequence, kept.elapsed_ns) == (1, 1000, 1000 * MS)


def test_time_starts_at_first_scan():
    background = ScanBackground(300 * MS)

    results = [background.extract_foreground(scan(ms, PERSON)) for ms in (5000, 5299, 5300)]

    assert results[:2] == [None, None]
    assert results[2] is not None


def test_zero_duration_keeps_every_point():
    frame = scan(0, CHAIR, PERSON)

    assert ScanBackground(0).extract_foreground(frame) == frame


@pytest.mark.parametrize(("seen", "kept"), [(2, (PERSON,)), (3, ())])
def test_needs_repeated_evidence(seen, kept):
    # A person who crosses the area during learning must not leave a blind path.
    background = learn(*[[PERSON]] * seen, *[[CHAIR]] * (10 - seen))

    assert foreground(background, PERSON) == kept


def test_dense_scan_counts_once():
    background = learn([PERSON] * 50, *[[CHAIR]] * 9)

    assert foreground(background, PERSON) == (PERSON,)


@pytest.mark.parametrize("corner", [(0, 0), (49, 49), (-1, -1), (-50, -50)])
def test_noise_across_cell_edge_is_hidden(corner):
    background = learn(*[[corner]] * 10)
    x, y = corner

    assert foreground(background, (x - 30, y), (x + 30, y), (x, y - 30), (x, y + 30)) == ()


def test_margin_is_limited():
    background = learn(*[[CHAIR]] * 10)

    assert foreground(background, (1100, 1000), (899, 1000)) == ((1100, 1000), (899, 1000))


def test_extreme_coordinates():
    corners = ((INT32_MIN, INT32_MAX), (INT32_MAX, INT32_MIN))
    background = learn(*[corners] * 10)

    assert foreground(background, *corners, PERSON) == (PERSON,)


def test_too_many_cells_is_an_error():
    # A cut would leave part of the room out of the background without a sign.
    points = [(x * 50, y * 50) for x in range(1001) for y in range(100)]

    with pytest.raises(ValueError, match="background"):
        ScanBackground(1000 * MS).extract_foreground(scan(0, *points))


def test_points_near_the_last_person_are_not_learned():
    """A person can move to a new place after the learning, and this one must not stay blind."""
    background = learn(*[[PERSON, CHAIR]] * 10, person_mm=PERSON)

    assert foreground(background, PERSON, CHAIR) == (PERSON,)


def test_points_near_the_last_person_are_kept_in_beam_order():
    background = learn(*[[CHAIR, PERSON]] * 10)
    frame = scan(1000, CHAIR, PERSON, (5000, 0))

    assert background.extract_foreground(frame, PERSON).points_mm == (PERSON, (5000, 0))


def test_area_of_the_last_person_covers_both_legs():
    """The leg points of a still person were up to 264 mm from the kept position in simulation."""
    x, y = PERSON
    leg = (x, y + 264)
    background = learn(*[[leg]] * 10)

    assert background.extract_foreground(scan(1000, leg), PERSON).points_mm == (leg,)


def test_area_of_the_last_person_has_a_limit():
    x, y = PERSON
    edge, outside = (x + round(PERSON_RADIUS_MM), y), (x + round(PERSON_RADIUS_MM) + 1, y)
    background = learn(*[[edge, outside]] * 10)

    kept = background.extract_foreground(scan(1000, edge, outside), PERSON)

    assert kept.points_mm == (edge,)
