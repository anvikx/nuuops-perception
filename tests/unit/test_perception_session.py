"""A lock must follow only the confirmed person and must clear when the evidence ends."""

from dataclasses import replace
from functools import partial
from itertools import pairwise
from math import dist

import pytest
import torch

from nuuops_perception.app.session_factory import create_session
from nuuops_perception.model.acquisition_zone import AcquisitionZone
from nuuops_perception.model.diagnostics.association_outcome import AssociationOutcome
from nuuops_perception.model.diagnostics.detection_diagnostic import DetectionDiagnostic
from nuuops_perception.model.diagnostics.scan_outcome import ScanOutcome
from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.person_candidate import PersonCandidate
from nuuops_perception.model.position_source import PositionSource
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.service.diagnostic_recorder import DiagnosticRecorder
from nuuops_perception.service.perception_session import PerceptionSession
from nuuops_perception.tracking.stone_soup_tracker import StoneSoupTracker
from synthetic_room import FORWARD_BEAM, FixedNetwork

STREAM = 7
POSE = LaserPose(0, 0, 0.0)
MS = 1_000_000
PERIOD_MS = 100
LEG_OFFSETS_MM = ((-40, 10), (-20, -8), (0, -12), (20, -8), (40, 10))
LEG_SEPARATION_MM = 240
# Wider than the gap between two legs, and narrower than the gap between two people here.
PERSON_GAP_MM = 300
ZONE = AcquisitionZone(center_mm=(2000.0, 0.0), radius_mm=600.0)
AHEAD = (2000, 0)
TOLERANCE_MS = 300
# The old rules: search from the first scan, and end the target at the first miss.
IMMEDIATE = {"background_duration_ns": 0, "miss_tolerance_ns": 0}
NO_PEOPLE = FixedNetwork({})


def person(center):
    x, y = center
    half = LEG_SEPARATION_MM // 2
    return tuple((x + dx, y + side + dy) for side in (-half, half) for dx, dy in LEG_OFFSETS_MM)


class PeopleDetector:
    """Finds each person() in the scan, until the harness makes it fail or take time."""

    def __init__(self, harness, diagnostics):
        self.harness = harness
        self.diagnostics = diagnostics
        self.scan_count = 0

    def detect(self, frame):
        self.scan_count += 1
        if self.harness.detector_error is not None:
            raise self.harness.detector_error
        self.harness.now_ns += self.harness.detector_delay_ns
        if self.harness.detector_misses:
            return ()

        points = frame.points_mm
        starts = [
            index
            for index, (last, point) in enumerate(pairwise(points), start=1)
            if dist(last, point) > PERSON_GAP_MM
        ]
        groups = [
            points[start:end] for start, end in pairwise([0, *starts, len(points)]) if end > start
        ]
        candidates = tuple(
            PersonCandidate(
                tuple(sum(axis) / len(group) for axis in zip(*group, strict=True)), 0.95
            )
            for group in groups
        )
        if self.diagnostics is not None:
            self.diagnostics.record_detection(lambda: DetectionDiagnostic(candidates, ()))
        return candidates


class Harness:
    def __init__(self):
        self.now_ns = 0
        self.sequence = 0
        self.detector_error = None
        self.detector_misses = False
        self.detector_delay_ns = 0
        self.detectors = []
        self.start()

    def start(self, diagnostics=None, **limits_ns):
        """Replace the session and acquire a target with it."""
        self.session = PerceptionSession(
            detector_factory=lambda: self.make_detector(diagnostics),
            tracker_factory=partial(StoneSoupTracker, diagnostics=diagnostics),
            clock_ns=lambda: self.now_ns,
            diagnostics=diagnostics,
            **{**IMMEDIATE, **limits_ns},
        )
        self.session.acquire(STREAM, ZONE)

    def make_detector(self, diagnostics):
        self.detectors.append(PeopleDetector(self, diagnostics))
        return self.detectors[-1]

    def frame(self, *people, after_ms=PERIOD_MS):
        self.now_ns += after_ms * MS
        self.sequence += 1
        points = tuple(point for center in people for point in person(center))
        return ScanFrame(STREAM, self.sequence, self.now_ns, points, POSE)

    def see(self, *people, after_ms=PERIOD_MS):
        return self.session.observe(self.frame(*people, after_ms=after_ms))

    def propose(self):
        for _ in range(2):
            self.see(AHEAD)
        return self.see(AHEAD)

    def lock(self):
        return self.session.confirm(self.propose().candidate_id)


@pytest.fixture
def harness():
    return Harness()


@pytest.mark.parametrize("field", ["stale_timeout_ns", "stable_duration_ns"])
def test_rejects_non_positive_duration(field):
    with pytest.raises(ValueError, match=f"{field} must be from 1"):
        create_session(NO_PEOPLE, **{field: 0})


def test_proposes_only_after_three_stable_frames(harness):
    first = harness.see(AHEAD)
    second = harness.see(AHEAD, after_ms=300)
    third = harness.see(AHEAD)

    assert first.status is second.status is TargetStatus.ACQUIRING
    assert third.status is TargetStatus.AWAITING_CONFIRMATION
    assert third.sequence == harness.sequence
    assert third.position_mm == pytest.approx(AHEAD, abs=50)


def test_frames_alone_do_not_satisfy_duration(harness):
    statuses = [harness.see(AHEAD, after_ms=50).status for _ in range(5)]

    assert statuses[:4] == [TargetStatus.ACQUIRING] * 4
    assert statuses[4] is TargetStatus.AWAITING_CONFIRMATION


def test_jumping_candidate_is_not_stable(harness):
    for x in (1700, 2100, 1700, 2100, 1700):
        observation = harness.see((x, 0))

    assert observation.status is TargetStatus.ACQUIRING


def test_two_people_in_zone_give_no_proposal(harness):
    for _ in range(5):
        observation = harness.see((2000, -400), (2000, 400))

    assert observation.status is TargetStatus.ACQUIRING


def test_vanished_proposal_cannot_be_confirmed(harness):
    old_id = harness.propose().candidate_id

    harness.see()

    assert harness.session.confirm(old_id).status is TargetStatus.ACQUIRING
    assert harness.propose().candidate_id != old_id


def test_wrong_candidate_is_not_locked(harness):
    harness.propose()

    assert harness.session.confirm("other").status is TargetStatus.AWAITING_CONFIRMATION


def test_expired_proposal_cannot_be_confirmed(harness):
    candidate_id = harness.propose().candidate_id
    harness.now_ns += 500 * MS

    assert harness.session.confirm(candidate_id).status is TargetStatus.STALE


def test_locked_target_is_followed_out_of_zone(harness):
    harness.lock()

    for x in range(2100, 3100, 100):
        observation = harness.see((x, 0))

    assert observation.status is TargetStatus.LOCKED
    assert observation.position_mm[0] > ZONE.center_mm[0] + ZONE.radius_mm
    assert observation.velocity_mm_s[0] > 0


def test_miss_loses_lock_without_replacement(harness):
    harness.lock()

    assert harness.see().status is TargetStatus.LOST
    assert harness.see(AHEAD).position_mm is None
    assert harness.session.current().status is TargetStatus.LOST


def test_competing_candidates_are_ambiguous(harness):
    harness.lock()

    observation = harness.see((2000, -100), (2000, 500))

    assert observation.status is TargetStatus.AMBIGUOUS
    assert observation.position_mm is None


def test_silence_makes_lock_stale(harness):
    harness.lock()
    harness.now_ns += 499 * MS
    assert harness.session.current().status is TargetStatus.LOCKED

    harness.now_ns += MS

    assert harness.session.current().status is TargetStatus.STALE
    assert harness.see(AHEAD).status is TargetStatus.STALE


def test_no_scan_after_acquire_is_stale(harness):
    harness.now_ns += 500 * MS

    assert harness.session.current().status is TargetStatus.STALE


def test_old_input_is_stale(harness):
    harness.lock()
    frame = harness.frame(AHEAD)

    assert harness.session.observe(frame, age_ns=500 * MS).status is TargetStatus.STALE


def test_input_age_shortens_deadline(harness):
    harness.lock()
    harness.session.observe(harness.frame(AHEAD), age_ns=400 * MS)

    harness.now_ns += 100 * MS

    assert harness.session.current().status is TargetStatus.STALE


def test_negative_age_is_rejected(harness):
    with pytest.raises(ValueError, match="age_ns"):
        harness.session.observe(harness.frame(AHEAD), age_ns=-1)


def test_scan_that_came_in_time_and_then_waited_keeps_the_target(harness):
    """A busy caller must not end a target whose scan came before the deadline."""
    harness.lock()
    frame = harness.frame(AHEAD)

    harness.now_ns += 450 * MS
    seen = harness.session.observe(frame, age_ns=450 * MS, waited_ns=450 * MS)

    assert seen.status is TargetStatus.LOCKED


def test_scan_that_came_after_the_deadline_is_stale_also_when_it_waited(harness):
    """The wait must not hide that the scan came late."""
    harness.lock()
    frame = harness.frame(AHEAD)

    harness.now_ns += 500 * MS
    seen = harness.session.observe(frame, age_ns=50 * MS, waited_ns=50 * MS)

    assert seen.status is TargetStatus.STALE


def test_wait_longer_than_the_age_is_rejected(harness):
    with pytest.raises(ValueError, match="waited_ns"):
        harness.session.observe(harness.frame(AHEAD), age_ns=1, waited_ns=2)


def test_scan_time_gap_is_stale_when_delivered_fast(harness):
    harness.lock()
    frame = ScanFrame(STREAM, harness.sequence + 1, harness.now_ns + 500 * MS, person(AHEAD), POSE)

    assert harness.session.observe(frame).status is TargetStatus.STALE


@pytest.mark.parametrize(("stream_id", "sequence"), [(STREAM, 1), (STREAM + 1, 100)])
def test_rejected_scan_does_not_renew_age(harness, stream_id, sequence):
    locked = harness.lock()
    harness.now_ns += 400 * MS
    frame = ScanFrame(stream_id, sequence, harness.now_ns, (), POSE)

    assert harness.session.observe(frame) == locked

    harness.now_ns += 100 * MS
    assert harness.session.current().status is TargetStatus.STALE


def test_new_acquisition_rejects_older_scan(harness):
    old = harness.frame(AHEAD)
    harness.lock()
    harness.session.acquire(STREAM, ZONE)

    harness.session.observe(old)
    harness.now_ns += 500 * MS

    assert harness.session.current().status is TargetStatus.STALE


@pytest.mark.parametrize(
    ("stream_id", "status"),
    [(STREAM, TargetStatus.LOST), (STREAM + 1, TargetStatus.LOCKED)],
)
def test_interrupt_clears_only_active_stream(harness, stream_id, status):
    harness.lock()

    assert harness.session.interrupt(stream_id).status is status


def test_cancel_clears_lock(harness):
    harness.lock()

    assert harness.session.cancel().status is TargetStatus.IDLE
    assert harness.see(AHEAD).status is TargetStatus.IDLE


def test_detector_failure_clears_lock(harness):
    harness.lock()
    harness.detector_error = RuntimeError("detector broke")

    with pytest.raises(RuntimeError, match="detector broke"):
        harness.see(AHEAD)

    assert harness.session.current().status is TargetStatus.LOST


def test_slow_detection_is_stale(harness):
    harness.lock()
    harness.detector_delay_ns = 500 * MS

    assert harness.see(AHEAD).status is TargetStatus.STALE


@pytest.mark.parametrize("age_ns", [float("nan"), 0.0, True])
def test_non_int_age_is_rejected(harness, age_ns):
    locked = harness.lock()
    harness.now_ns += 400 * MS

    with pytest.raises(TypeError, match="age_ns"):
        harness.session.observe(harness.frame(AHEAD, after_ms=0), age_ns=age_ns)

    assert harness.session.current() == locked
    harness.now_ns += 100 * MS
    assert harness.session.current().status is TargetStatus.STALE


@pytest.mark.parametrize("field", ["stale_timeout_ns", "stable_duration_ns"])
@pytest.mark.parametrize("value", [float("nan"), 1.5, True])
def test_rejects_non_int_duration(field, value):
    with pytest.raises(TypeError, match=field):
        create_session(NO_PEOPLE, **{field: value})


@pytest.mark.parametrize("method", ["acquire", "interrupt"])
@pytest.mark.parametrize(
    ("stream_id", "error"), [(True, TypeError), (-1, ValueError), (2**63, ValueError)]
)
def test_invalid_stream_id_changes_nothing(harness, method, stream_id, error):
    harness.session.acquire(1, ZONE)
    before = harness.session.current()
    arguments = (stream_id, ZONE) if method == "acquire" else (stream_id,)

    with pytest.raises(error, match="stream_id"):
        getattr(harness.session, method)(*arguments)

    assert harness.session.current() == before


@pytest.fixture
def recorder(harness):
    recorder = DiagnosticRecorder(timer_ns=lambda: harness.now_ns)
    harness.start(recorder)
    return recorder


def test_frame_explains_locked_scan(harness, recorder):
    harness.lock()

    observation = harness.session.observe(harness.frame(AHEAD), age_ns=3 * MS)

    frame = recorder.latest
    assert (frame.stream_id, frame.sequence) == (STREAM, harness.sequence)
    assert (frame.elapsed_ns, frame.age_ns) == (harness.now_ns, 3 * MS)
    assert frame.point_count == 10
    assert frame.outcome is ScanOutcome.PROCESSED
    assert frame.observation == observation
    assert len(frame.detection.candidates) == 1
    assert frame.association.outcome is AssociationOutcome.MATCHED
    assert frame.association.filtered_position_mm == observation.position_mm
    assert frame.association.filtered_velocity_mm_s == observation.velocity_mm_s
    # The tracker receives the same candidate that the detector found.
    assert (
        frame.association.measurements[0].position_mm == frame.detection.candidates[0].position_mm
    )
    assert frame.error is frame.record_error is None


def test_first_sighting_has_no_association(harness, recorder):
    harness.see(AHEAD)

    assert len(recorder.latest.detection.candidates) == 1
    assert recorder.latest.association is None


def test_loss_keeps_its_explanation(harness, recorder):
    harness.lock()
    harness.see()
    # Ignored scans after the loss must not evict the scan that explains it.
    for _ in range(200):
        harness.see(AHEAD)

    frame = recorder.latest
    assert frame.observation.status is TargetStatus.LOST
    assert frame.association.outcome is AssociationOutcome.NO_MATCH
    assert frame.detection.candidates == ()


def test_frame_explains_ambiguity(harness, recorder):
    harness.lock()
    harness.see((2000, -100), (2000, 500))

    frame = recorder.latest
    assert frame.outcome is ScanOutcome.PROCESSED
    assert frame.observation.status is TargetStatus.AMBIGUOUS
    assert frame.association.outcome is AssociationOutcome.AMBIGUOUS


@pytest.mark.parametrize(("stream_id", "sequence"), [(STREAM, 1), (STREAM + 1, 100)])
def test_ignored_scan_has_no_results(harness, recorder, stream_id, sequence):
    locked = harness.lock()

    harness.session.observe(ScanFrame(stream_id, sequence, harness.now_ns + 1, person(AHEAD), POSE))

    frame = recorder.latest
    assert (frame.stream_id, frame.sequence) == (stream_id, sequence)
    assert frame.outcome is ScanOutcome.IGNORED
    assert frame.observation == locked
    assert frame.detection is frame.association is None


@pytest.mark.parametrize(
    ("after_ms", "age_ns"),
    [
        pytest.param(500, 0, id="silence"),
        pytest.param(PERIOD_MS, 500 * MS, id="old-input"),
    ],
)
def test_expired_scan_is_not_detected(harness, recorder, after_ms, age_ns):
    harness.lock()

    harness.session.observe(harness.frame(AHEAD, after_ms=after_ms), age_ns=age_ns)

    frame = recorder.latest
    assert frame.sequence == harness.sequence
    assert frame.outcome is ScanOutcome.EXPIRED
    assert frame.observation.status is TargetStatus.STALE
    assert frame.detection is frame.association is None


def test_scan_time_gap_is_expired(harness, recorder):
    harness.lock()
    frame = ScanFrame(STREAM, harness.sequence + 1, harness.now_ns + 500 * MS, person(AHEAD), POSE)

    harness.session.observe(frame)

    assert recorder.latest.outcome is ScanOutcome.EXPIRED
    assert recorder.latest.detection is None


def test_slow_scan_shows_duration(harness, recorder):
    harness.lock()
    harness.detector_delay_ns = 500 * MS

    harness.see(AHEAD)

    frame = recorder.latest
    assert frame.outcome is ScanOutcome.EXPIRED
    assert frame.processing_ns == 500 * MS


def test_detection_time_is_of_the_last_scan_only(harness):
    """A scan without detection must not show the slow detection of the scan before it."""
    harness.detector_delay_ns = 70 * MS
    frame = harness.frame(AHEAD)
    harness.session.observe(frame)
    assert harness.session.detection_ns == 70 * MS

    harness.session.observe(frame)
    assert harness.session.detection_ns == 0


def test_failed_scan_shows_error(harness, recorder):
    harness.lock()
    harness.detector_error = RuntimeError("detector broke")

    with pytest.raises(RuntimeError, match="detector broke"):
        harness.see(AHEAD)

    frame = recorder.latest
    assert frame.sequence == harness.sequence
    assert frame.outcome is ScanOutcome.FAILED
    assert frame.error == "RuntimeError: detector broke"
    assert frame.observation.status is TargetStatus.LOST


def test_invalid_age_is_not_recorded(harness, recorder):
    with pytest.raises(ValueError, match="age_ns"):
        harness.session.observe(harness.frame(AHEAD), age_ns=-1)

    assert recorder.frames == ()


def broken_timer_ns():
    msg = "no timer"
    raise OSError(msg)


def test_broken_timer_keeps_target(harness):
    recorder = DiagnosticRecorder(timer_ns=broken_timer_ns)
    harness.start(recorder)

    assert harness.lock().status is TargetStatus.LOCKED
    assert harness.see(AHEAD).status is TargetStatus.LOCKED
    assert recorder.latest.record_error == "OSError: no timer"


def test_broken_timer_keeps_scan_error(harness):
    harness.start(DiagnosticRecorder(timer_ns=broken_timer_ns))
    harness.detector_error = RuntimeError("detector broke")

    with pytest.raises(RuntimeError, match="detector broke"):
        harness.see(AHEAD)


@pytest.mark.parametrize("field", ["miss_tolerance_ns", "background_duration_ns"])
@pytest.mark.parametrize(
    ("value", "error"), [(-1, ValueError), (2**63, ValueError), (0.5, TypeError)]
)
def test_rejects_invalid_limit(field, value, error):
    with pytest.raises(error, match=field):
        create_session(NO_PEOPLE, **{field: value})


@pytest.fixture
def tolerant(harness):
    """A harness whose target survives misses for TOLERANCE_MS."""
    harness.start(miss_tolerance_ns=TOLERANCE_MS * MS)
    return harness


def test_lock_is_predicted_until_tolerance(tolerant):
    locked = tolerant.lock()
    assert (locked.position_source, locked.measurement_age_ns) == (PositionSource.MEASURED, 0)

    missed = [tolerant.see() for _ in range(3)]

    # A miss that is exactly as old as the tolerance is still tolerated.
    assert [seen.measurement_age_ns for seen in missed] == [100 * MS, 200 * MS, 300 * MS]
    for seen in missed:
        assert seen.status is TargetStatus.LOCKED
        assert seen.position_source is PositionSource.PREDICTED
        assert seen.candidate_id == locked.candidate_id
    assert missed[-1].sequence == tolerant.sequence
    assert tolerant.see().status is TargetStatus.LOST
    assert tolerant.see(AHEAD).status is TargetStatus.LOST


def test_measured_match_restarts_tolerance(tolerant):
    tolerant.lock()

    for _ in range(3):
        tolerant.see()
        tolerant.see()
        found = tolerant.see(AHEAD)

        assert found.status is TargetStatus.LOCKED
        assert (found.position_source, found.measurement_age_ns) == (PositionSource.MEASURED, 0)


def test_prediction_follows_the_walk(tolerant):
    tolerant.lock()
    for x in range(2050, 2550, 50):
        tolerant.see((x, 0))

    missed = [tolerant.see() for _ in range(2)]
    found = tolerant.see((2650, 0))

    assert missed[1].position_mm == pytest.approx((2600, 0), abs=50)
    assert found.position_source is PositionSource.MEASURED


def test_far_person_does_not_take_lock(tolerant):
    tolerant.lock()

    seen = [tolerant.see((3000, 0)) for _ in range(4)]

    assert [observation.status for observation in seen] == [TargetStatus.LOCKED] * 3 + [
        TargetStatus.LOST
    ]
    assert seen[2].position_mm == pytest.approx(AHEAD, abs=50)


def test_ambiguity_ends_predicted_lock(tolerant):
    tolerant.lock()
    tolerant.see()

    assert tolerant.see((2000, -100), (2000, 500)).status is TargetStatus.AMBIGUOUS


def test_silence_ends_predicted_lock(tolerant):
    tolerant.lock()
    tolerant.see()

    tolerant.now_ns += 500 * MS

    assert tolerant.session.current().status is TargetStatus.STALE


def test_proposal_survives_short_miss(tolerant):
    proposed = tolerant.propose()
    assert (proposed.position_source, proposed.measurement_age_ns) == (PositionSource.MEASURED, 0)

    missed = tolerant.see()

    assert missed.status is TargetStatus.AWAITING_CONFIRMATION
    assert missed.candidate_id == proposed.candidate_id
    assert missed.position_source is PositionSource.PREDICTED
    assert missed.measurement_age_ns == 100 * MS


def test_predicted_proposal_is_not_locked(tolerant):
    candidate_id = tolerant.propose().candidate_id
    missed = tolerant.see()

    assert tolerant.session.confirm(candidate_id) == missed

    tolerant.see(AHEAD)
    assert tolerant.session.confirm(candidate_id).status is TargetStatus.LOCKED


def test_proposal_ends_after_tolerance(tolerant):
    candidate_id = tolerant.propose().candidate_id

    statuses = [tolerant.see().status for _ in range(4)]

    assert statuses == [TargetStatus.AWAITING_CONFIRMATION] * 3 + [TargetStatus.ACQUIRING]
    assert tolerant.propose().candidate_id != candidate_id


def test_misses_are_not_stable_evidence(tolerant):
    tolerant.see(AHEAD)
    tolerant.see()
    second = tolerant.see(AHEAD)

    # Two sightings in 300 ms are long enough but too few.
    assert second.status is TargetStatus.ACQUIRING
    assert tolerant.see(AHEAD).status is TargetStatus.AWAITING_CONFIRMATION


def test_miss_adds_no_stable_time(tolerant):
    for _ in range(3):
        tolerant.see(AHEAD, after_ms=50)

    # The scan is 250 ms after the first sighting, but the sightings cover only 100 ms.
    assert tolerant.see(after_ms=150).status is TargetStatus.ACQUIRING


def test_jump_near_anchor_resets_proposal(tolerant):
    for y in (0, *range(0, -141, -10), *[-140] * 10):
        proposed = tolerant.see((2000, y))
    assert proposed.status is TargetStatus.AWAITING_CONFIRMATION

    # Both places are near the anchor, but one person cannot move 280 mm in one scan.
    assert tolerant.see((2000, 140)).status is TargetStatus.ACQUIRING


@pytest.mark.parametrize(
    "people", [((2300, 0),), ((2000, -400), (2000, 400))], ids=["elsewhere", "second-person"]
)
def test_conflict_resets_proposal(tolerant, people):
    tolerant.propose()

    assert tolerant.see(*people).status is TargetStatus.ACQUIRING


def test_moving_prediction_is_not_stable(tolerant):
    # The person moves at 500 mm/s. After two misses the prediction is out of the stable radius.
    for x in (1900, 1950, 2000):
        proposed = tolerant.see((x, 0))
    assert proposed.status is TargetStatus.AWAITING_CONFIRMATION

    tolerant.see()

    assert tolerant.see().status is TargetStatus.ACQUIRING


def test_person_outside_the_zone_does_not_stop_the_proposal(harness):
    for _ in range(3):
        observation = harness.see((2000, 0), (2000, 900))

    assert observation.status is TargetStatus.AWAITING_CONFIRMATION
    assert observation.position_mm == pytest.approx(AHEAD, abs=50)


def test_acquire_makes_new_detector(harness):
    # A detector keeps a memory of the scans of one search, which must not reach the next one.
    harness.lock()
    old_detector = harness.detectors[-1]
    old_scan_count = old_detector.scan_count

    harness.session.acquire(STREAM, ZONE)
    harness.see(AHEAD)

    assert old_scan_count > 0
    assert old_detector.scan_count == old_scan_count
    assert harness.detectors[-1].scan_count == 1


@pytest.fixture
def learning(harness):
    """A harness that learns the background for one second after acquire()."""
    harness.start(background_duration_ns=1000 * MS)
    return harness


def test_static_pair_is_never_proposed(learning):
    statuses = {learning.see(AHEAD).status for _ in range(100)}

    assert statuses == {TargetStatus.ACQUIRING}


def test_person_is_proposed_after_learning(learning):
    chair = (2300, -350)
    for _ in range(10):
        assert learning.see(chair).status is TargetStatus.ACQUIRING

    seen = [learning.see(chair, (1900, 200)) for _ in range(3)]

    assert seen[-1].status is TargetStatus.AWAITING_CONFIRMATION
    assert seen[-1].position_mm == pytest.approx((1900, 200), abs=20)


def test_locked_person_can_stop_anywhere(learning):
    # The background must not hide a confirmed person who stops where furniture was seen.
    for _ in range(10):
        learning.see((2000, 500))
    for _ in range(3):
        proposed = learning.see(AHEAD)
    learning.session.confirm(proposed.candidate_id)

    for y in range(50, 501, 50):
        learning.see((2000, y))
    for _ in range(20):
        observation = learning.see((2000, 500))

    assert observation.status is TargetStatus.LOCKED
    assert observation.position_mm == pytest.approx((2000, 500), abs=30)


def test_new_acquisition_learns_again(learning):
    for _ in range(10):
        learning.see(AHEAD)
    learning.session.acquire(STREAM, ZONE)

    # The furniture is gone, so the place is free for a person.
    for _ in range(10):
        learning.see()
    for _ in range(3):
        observation = learning.see(AHEAD)

    assert observation.status is TargetStatus.AWAITING_CONFIRMATION


def test_silence_while_learning_is_stale(learning):
    learning.see()
    learning.now_ns += 500 * MS

    assert learning.session.current().status is TargetStatus.STALE


def test_created_session_records_detection_and_association(harness):
    recorder = DiagnosticRecorder()
    session = create_session(
        FixedNetwork({FORWARD_BEAM: 1.0}),
        clock_ns=lambda: harness.now_ns,
        diagnostics=recorder,
        **IMMEDIATE,
    )
    session.acquire(STREAM, ZONE)

    for _ in range(2):
        session.observe(replace(harness.frame(), points_mm=(AHEAD,)))

    assert len(recorder.latest.detection.candidates) == 1
    assert recorder.latest.association.outcome is AssociationOutcome.MATCHED


def test_created_session_starts_each_search_with_empty_memory(harness):
    # Sessions share the network, so persons of the last search must not reach it again.
    memories = []

    def remember(cutouts, memory):
        memories.append(memory)
        score, offset, _ = NO_PEOPLE(cutouts, memory)
        return score, offset, torch.ones(1)

    session = create_session(remember, clock_ns=lambda: harness.now_ns, **IMMEDIATE)
    for _ in range(2):
        session.acquire(STREAM, ZONE)
        session.observe(harness.frame(AHEAD))
        session.observe(harness.frame(AHEAD))

    assert [memory is None for memory in memories] == [True, False, True, False]


def test_default_learns_three_seconds(harness):
    # The beam straight ahead is sure of a person, but in an empty scan it has no range.
    harness.session = create_session(
        FixedNetwork({FORWARD_BEAM: 1.0}), clock_ns=lambda: harness.now_ns
    )
    harness.session.acquire(STREAM, ZONE)

    def see_ahead():
        return harness.session.observe(replace(harness.frame(), points_mm=(AHEAD,)))

    for _ in range(30):
        harness.see()

    assert [see_ahead().status for _ in range(3)][-1] is TargetStatus.AWAITING_CONFIRMATION
    harness.session.confirm(harness.session.current().candidate_id)
    assert [harness.see().status for _ in range(6)] == [TargetStatus.LOCKED] * 5 + [
        TargetStatus.LOST
    ]


def missed(harness, *people):
    """Observe a scan that shows the people while the detector reports nobody."""
    harness.detector_misses = True
    observation = harness.see(*people)
    harness.detector_misses = False
    return observation


def test_legs_keep_the_target_measured_when_the_detector_misses(harness):
    harness.lock()
    harness.see(AHEAD)

    observation = missed(harness, (2050, 0))

    assert observation.status is TargetStatus.LOCKED
    assert observation.position_source is PositionSource.MEASURED
    assert observation.position_mm[0] > AHEAD[0]


def test_legs_alone_end_after_their_limit(harness):
    harness.lock()
    harness.see(AHEAD)

    statuses = [missed(harness, AHEAD).status for _ in range(11)]

    assert statuses == [TargetStatus.LOCKED] * 10 + [TargetStatus.LOST]


def test_a_detection_renews_the_time_for_legs(harness):
    harness.lock()
    harness.see(AHEAD)
    for _ in range(8):
        missed(harness, AHEAD)

    harness.see(AHEAD)

    assert all(missed(harness, AHEAD).status is TargetStatus.LOCKED for _ in range(8))


def test_legs_do_not_replace_a_person_who_left(harness):
    harness.lock()
    harness.see(AHEAD)

    assert missed(harness).status is TargetStatus.LOST
