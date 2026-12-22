"""The tracker must follow one walking person and never pick between two plausible ones."""

import gc
import math

import pytest
from stonesoup.types.state import State

from nuuops_perception.model.ambiguous_match import AmbiguousMatch
from nuuops_perception.tracking.stone_soup_tracker import StoneSoupTracker

SCAN_NS = 100_000_000


def walk(tracker, first_scan, scans, step_mm, start_mm=0.0):
    outcome = None
    for step in range(1, scans + 1):
        candidate = (start_mm + step * step_mm, 0.0)
        outcome = tracker.advance((candidate,), (first_scan + step) * SCAN_NS)
        assert outcome is not None, f"lost at step {step}"
    return outcome


@pytest.mark.parametrize("step_mm", [100.0, 150.0, -150.0])
def test_follows_walk_from_rest(step_mm):
    tracker = StoneSoupTracker((0.0, 0.0), 0)

    position_mm, velocity_mm_s = walk(tracker, 0, 30, step_mm)

    assert position_mm == pytest.approx((30 * step_mm, 0.0), abs=20.0)
    assert velocity_mm_s == pytest.approx((10 * step_mm, 0.0), abs=50.0)


@pytest.mark.parametrize("step_mm", [100.0, 150.0])
def test_follows_start_after_long_stop(step_mm):
    # A settled estimate has a small gate. It must still accept the first steps.
    tracker = StoneSoupTracker((0.0, 0.0), 0)
    walk(tracker, 0, 100, 0.0)

    position_mm, _ = walk(tracker, 100, 20, step_mm)

    assert position_mm == pytest.approx((20 * step_mm, 0.0), abs=50.0)


def test_uses_actual_interval():
    tracker = StoneSoupTracker((0.0, 0.0), 0)
    elapsed_ns = 0
    for interval_ns in (100, 250, 30, 100, 180, 100, 400, 100, 100, 200) * 2:
        elapsed_ns += interval_ns * 1_000_000
        x_mm = elapsed_ns / 1_000_000  # 1 m/s
        outcome = tracker.advance(((x_mm, 0.0),), elapsed_ns)

    assert outcome is not None
    position_mm, velocity_mm_s = outcome
    assert position_mm == pytest.approx((x_mm, 0.0), abs=20.0)
    assert velocity_mm_s == pytest.approx((1000.0, 0.0), abs=50.0)


def test_far_candidate_is_ignored():
    tracker = StoneSoupTracker((0.0, 0.0), 0)

    outcome = tracker.advance(((3000.0, 0.0), (100.0, 0.0)), SCAN_NS)

    assert outcome is not None
    assert outcome[0][0] == pytest.approx(100.0, abs=20.0)


@pytest.mark.parametrize("candidates", [(), ((2000.0, 0.0),), ((0.0, -2000.0), (2000.0, 0.0))])
def test_lost_returns_none(candidates):
    tracker = StoneSoupTracker((0.0, 0.0), 0)

    assert tracker.advance(candidates, SCAN_NS) is None


@pytest.mark.parametrize("elapsed_ns", [2 * SCAN_NS, 60 * 10 * SCAN_NS])
def test_jump_is_bounded_after_a_gap(elapsed_ns):
    # The statistical gate becomes large in a long gap. The spatial limit does not.
    tracker = StoneSoupTracker((0.0, 0.0), 0)

    assert tracker.advance(((600.0, 0.0),), elapsed_ns) is None


def test_miss_does_not_change_estimate():
    tracker = StoneSoupTracker((0.0, 0.0), 0)
    control = StoneSoupTracker((0.0, 0.0), 0)

    tracker.advance((), SCAN_NS)

    candidates = ((200.0, 0.0),)
    assert tracker.advance(candidates, 2 * SCAN_NS) == control.advance(candidates, 2 * SCAN_NS)


@pytest.mark.parametrize(
    "candidates",
    [((50.0, 0.0), (-50.0, 0.0)), ((0.0, 0.0), (300.0, 0.0)), ((10.0, 0.0), (10.0, 0.0))],
)
def test_two_plausible_is_ambiguous(candidates):
    tracker = StoneSoupTracker((0.0, 0.0), 0)

    with pytest.raises(AmbiguousMatch):
        tracker.advance(candidates, SCAN_NS)


@pytest.mark.parametrize("elapsed_ns", [SCAN_NS, SCAN_NS - 1])
def test_rejects_old_scan(elapsed_ns):
    tracker = StoneSoupTracker((0.0, 0.0), 0)
    tracker.advance((), SCAN_NS)

    with pytest.raises(ValueError, match="elapsed_ns must increase"):
        tracker.advance((), elapsed_ns)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_rejects_non_finite_position(value):
    with pytest.raises(ValueError, match="finite"):
        StoneSoupTracker((value, 0.0), 0)

    tracker = StoneSoupTracker((0.0, 0.0), 0)
    with pytest.raises(ValueError, match="finite"):
        tracker.advance(((0.0, value),), SCAN_NS)


def test_memory_does_not_grow():
    def live_states():
        gc.collect()
        return sum(isinstance(item, State) for item in gc.get_objects())

    tracker = StoneSoupTracker((0.0, 0.0), 0)
    # Fills the bounded prediction caches inside Stone Soup.
    walk(tracker, 0, 300, 100.0)
    before = live_states()

    walk(tracker, 300, 300, 100.0, start_mm=30_000.0)

    assert live_states() - before < 50
