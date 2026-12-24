"""The tracker must follow one walking person and never pick between two plausible ones."""

import gc
import math

import pytest
from stonesoup.types.state import State

from nuuops_perception.model.ambiguous_match import AmbiguousMatch
from nuuops_perception.model.diagnostics.association_outcome import AssociationOutcome
from nuuops_perception.model.diagnostics.measurement_verdict import MeasurementVerdict
from nuuops_perception.model.person_candidate import PersonCandidate
from nuuops_perception.tracking.stone_soup_tracker import StoneSoupTracker

SCAN_NS = 100_000_000


def advance(tracker, positions_mm, elapsed_ns):
    candidates = tuple(PersonCandidate(position_mm, score=0.95) for position_mm in positions_mm)
    return tracker.advance(candidates, elapsed_ns)


def walk(tracker, first_scan, scans, step_mm, start_mm=0.0):
    outcome = None
    for step in range(1, scans + 1):
        candidate = (start_mm + step * step_mm, 0.0)
        outcome = advance(tracker, (candidate,), (first_scan + step) * SCAN_NS)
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
        outcome = advance(tracker, ((x_mm, 0.0),), elapsed_ns)

    assert outcome is not None
    position_mm, velocity_mm_s = outcome
    assert position_mm == pytest.approx((x_mm, 0.0), abs=20.0)
    assert velocity_mm_s == pytest.approx((1000.0, 0.0), abs=50.0)


def test_far_candidate_is_ignored():
    tracker = StoneSoupTracker((0.0, 0.0), 0)

    outcome = advance(tracker, ((3000.0, 0.0), (100.0, 0.0)), SCAN_NS)

    assert outcome is not None
    assert outcome[0][0] == pytest.approx(100.0, abs=20.0)


@pytest.mark.parametrize("candidates", [(), ((2000.0, 0.0),), ((0.0, -2000.0), (2000.0, 0.0))])
def test_lost_returns_none(candidates):
    tracker = StoneSoupTracker((0.0, 0.0), 0)

    assert advance(tracker, candidates, SCAN_NS) is None


@pytest.mark.parametrize("elapsed_ns", [2 * SCAN_NS, 60 * 10 * SCAN_NS])
def test_jump_is_bounded_after_a_gap(elapsed_ns):
    # The statistical gate becomes large in a long gap. The spatial limit does not.
    tracker = StoneSoupTracker((0.0, 0.0), 0)

    assert advance(tracker, ((600.0, 0.0),), elapsed_ns) is None


def test_miss_does_not_change_estimate():
    tracker = StoneSoupTracker((0.0, 0.0), 0)
    control = StoneSoupTracker((0.0, 0.0), 0)

    advance(tracker, (), SCAN_NS)

    candidates = ((200.0, 0.0),)
    assert advance(tracker, candidates, 2 * SCAN_NS) == advance(control, candidates, 2 * SCAN_NS)


@pytest.mark.parametrize(
    "candidates",
    [((50.0, 0.0), (-50.0, 0.0)), ((0.0, 0.0), (300.0, 0.0)), ((10.0, 0.0), (10.0, 0.0))],
)
def test_two_plausible_is_ambiguous(candidates):
    tracker = StoneSoupTracker((0.0, 0.0), 0)

    with pytest.raises(AmbiguousMatch):
        advance(tracker, candidates, SCAN_NS)


@pytest.mark.parametrize("second_mm", [(2799.9, 1000.0), (2000.0, 200.1), (2565.0, 1565.0)])
def test_second_person_limit(second_mm):
    # Only the first person is inside the gate, so the gate alone keeps the lock.
    tracker = StoneSoupTracker((2000.0, 1000.0), 0)

    with pytest.raises(AmbiguousMatch):
        advance(tracker, ((2000.0, 1000.0), second_mm), SCAN_NS)


@pytest.mark.parametrize("second_mm", [(2800.0, 1000.0), (2000.0, 200.0), (2566.0, 1566.0)])
def test_second_person_outside_the_limit_keeps_the_lock(second_mm):
    tracker = StoneSoupTracker((2000.0, 1000.0), 0)

    position_mm, _ = advance(tracker, ((2000.0, 1000.0), second_mm), SCAN_NS)

    assert position_mm == pytest.approx((2000.0, 1000.0))


def test_second_person_limit_is_from_the_last_position():
    # The target walks fast, so the prediction is 150 mm ahead of its last position.
    tracker = StoneSoupTracker((0.0, 0.0), 0)
    (last_x_mm, _), _ = walk(tracker, 0, 30, 150.0)
    beside_mm = (last_x_mm + 150.0, 0.0)

    assert advance(tracker, (beside_mm, (last_x_mm + 801.0, 0.0)), 31 * SCAN_NS) is not None


def test_two_near_people_without_a_match_are_ambiguous():
    # Neither person is inside the gate, but one of them can be the target.
    tracker = StoneSoupTracker((0.0, 0.0), 0)

    with pytest.raises(AmbiguousMatch):
        advance(tracker, ((700.0, 0.0), (-700.0, 0.0)), SCAN_NS)


def test_two_matches_far_from_the_last_position_are_ambiguous():
    # After misses, a fast person is expected beyond the ambiguity distance from the last match.
    tracker = StoneSoupTracker((0.0, 0.0), 0)
    last_mm, _ = walk(tracker, 0, 30, 150.0)
    expected_mm, _ = tracker.predict(37 * SCAN_NS)
    people_mm = tuple((expected_mm[0] + aside_mm, 0.0) for aside_mm in (-50.0, 50.0))
    assert all(math.dist(person_mm, last_mm) > 800 for person_mm in people_mm)

    with pytest.raises(AmbiguousMatch):
        advance(tracker, people_mm, 37 * SCAN_NS)


def test_ambiguity_does_not_change_estimate():
    tracker = StoneSoupTracker((0.0, 0.0), 0)
    control = StoneSoupTracker((0.0, 0.0), 0)

    with pytest.raises(AmbiguousMatch):
        advance(tracker, ((50.0, 0.0), (700.0, 0.0)), SCAN_NS)

    assert tracker.predict(2 * SCAN_NS) == control.predict(2 * SCAN_NS)


def test_predicts_along_the_walk():
    tracker = StoneSoupTracker((0.0, 0.0), 0)
    walk(tracker, 0, 30, 100.0)

    position_mm, velocity_mm_s = tracker.predict(33 * SCAN_NS)

    assert position_mm == pytest.approx((3300.0, 0.0), abs=50.0)
    assert velocity_mm_s == pytest.approx((1000.0, 0.0), abs=50.0)


def test_prediction_does_not_change_estimate():
    tracker = StoneSoupTracker((0.0, 0.0), 0)
    control = StoneSoupTracker((0.0, 0.0), 0)

    tracker.predict(SCAN_NS)

    candidates = ((200.0, 0.0),)
    assert advance(tracker, candidates, 2 * SCAN_NS) == advance(control, candidates, 2 * SCAN_NS)


@pytest.mark.parametrize("elapsed_ns", [SCAN_NS, SCAN_NS - 1])
def test_rejects_old_scan(elapsed_ns):
    tracker = StoneSoupTracker((0.0, 0.0), 0)
    advance(tracker, (), SCAN_NS)

    with pytest.raises(ValueError, match="elapsed_ns must increase"):
        advance(tracker, (), elapsed_ns)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_rejects_non_finite_position(value):
    with pytest.raises(ValueError, match="finite"):
        StoneSoupTracker((value, 0.0), 0)

    tracker = StoneSoupTracker((0.0, 0.0), 0)
    with pytest.raises(ValueError, match="finite"):
        advance(tracker, ((0.0, value),), SCAN_NS)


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


class AssociationProbe:
    """Keep the diagnostic of the last association."""

    def __init__(self):
        self.association = None

    def record_association(self, build):
        self.association = build()


def test_diagnoses_match():
    probe = AssociationProbe()
    tracker = StoneSoupTracker((0.0, 0.0), 0, probe)
    velocity_mm_s = walk(tracker, 0, 20, 100.0)[1]

    # One second-order step ahead: about 2000 mm plus 100 mm in 0.1 s.
    position_mm, _ = advance(tracker, ((2150.0, 0.0), (9000.0, 0.0)), 21 * SCAN_NS)

    association = probe.association
    assert association.outcome is AssociationOutcome.MATCHED
    assert association.predicted_position_mm == pytest.approx((2100.0, 0.0), abs=20.0)
    assert association.predicted_velocity_mm_s == pytest.approx(velocity_mm_s)
    assert association.filtered_position_mm == position_mm
    assert 2100.0 < position_mm[0] < 2150.0

    near, far = association.measurements
    assert near.position_mm == (2150.0, 0.0)
    assert near.verdict is MeasurementVerdict.PLAUSIBLE
    assert near.jump_mm == pytest.approx(50.0, abs=20.0)
    assert 0.0 < near.gate_distance < 3.035
    assert far.position_mm == (9000.0, 0.0)
    assert far.verdict is MeasurementVerdict.OUTSIDE_GATE
    assert far.jump_mm == pytest.approx(6900.0, abs=20.0)
    assert far.gate_distance is None


def test_diagnoses_jump_limit():
    probe = AssociationProbe()
    tracker = StoneSoupTracker((0.0, 0.0), 0, probe)

    # After 200 ms the statistical gate is wide, so only the spatial limit rejects 600 mm.
    assert advance(tracker, ((600.0, 0.0),), 2 * SCAN_NS) is None

    association = probe.association
    assert association.outcome is AssociationOutcome.NO_MATCH
    assert association.filtered_position_mm is None
    assert association.filtered_velocity_mm_s is None
    (measurement,) = association.measurements
    assert measurement.verdict is MeasurementVerdict.JUMP_TOO_FAR
    assert measurement.jump_mm == pytest.approx(600.0)


def test_diagnoses_ambiguity():
    probe = AssociationProbe()
    tracker = StoneSoupTracker((0.0, 0.0), 0, probe)

    with pytest.raises(AmbiguousMatch):
        advance(tracker, ((50.0, 0.0), (-50.0, 0.0)), SCAN_NS)

    assert probe.association.outcome is AssociationOutcome.AMBIGUOUS
    verdicts = [measurement.verdict for measurement in probe.association.measurements]
    assert verdicts == [MeasurementVerdict.PLAUSIBLE] * 2
    assert probe.association.filtered_position_mm is None


def test_diagnoses_second_person_outside_the_gate():
    probe = AssociationProbe()
    tracker = StoneSoupTracker((0.0, 0.0), 0, probe)

    with pytest.raises(AmbiguousMatch):
        advance(tracker, ((700.0, 0.0), (50.0, 0.0)), SCAN_NS)

    assert probe.association.outcome is AssociationOutcome.AMBIGUOUS
    assert probe.association.filtered_position_mm is None
    verdicts = [measurement.verdict for measurement in probe.association.measurements]
    assert verdicts == [MeasurementVerdict.PLAUSIBLE, MeasurementVerdict.OUTSIDE_GATE]


def test_diagnoses_prediction_without_candidates():
    probe = AssociationProbe()
    tracker = StoneSoupTracker((300.0, -200.0), 0, probe)

    assert advance(tracker, (), SCAN_NS) is None

    assert probe.association.outcome is AssociationOutcome.NO_MATCH
    assert probe.association.predicted_position_mm == pytest.approx((300.0, -200.0))
    assert probe.association.measurements == ()


def test_measurement_diagnostics_are_bounded():
    probe = AssociationProbe()
    tracker = StoneSoupTracker((0.0, 0.0), 0, probe)
    far = tuple((5000.0 + index, 0.0) for index in range(300))

    assert advance(tracker, (*far, (10.0, 0.0)), SCAN_NS) is not None

    assert probe.association.measurement_count == 301
    assert len(probe.association.measurements) == 256
    # The match is last in the input. It must survive the cut.
    assert probe.association.measurements[0].position_mm == (10.0, 0.0)
