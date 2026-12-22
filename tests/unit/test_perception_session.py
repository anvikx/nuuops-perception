"""A lock must follow only the confirmed person and must clear when the evidence ends."""

import pytest

from nuuops_perception.app.session_factory import create_session
from nuuops_perception.detection.leg_pair_detector import LegPairDetector
from nuuops_perception.model.acquisition_zone import AcquisitionZone
from nuuops_perception.model.diagnostics.association_outcome import AssociationOutcome
from nuuops_perception.model.diagnostics.scan_outcome import ScanOutcome
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.service.diagnostic_recorder import DiagnosticRecorder
from nuuops_perception.service.perception_session import PerceptionSession
from nuuops_perception.tracking.stone_soup_tracker import StoneSoupTracker

STREAM = 7
MS = 1_000_000
PERIOD_MS = 100
LEG_OFFSETS_MM = ((-40, 10), (-20, -8), (0, -12), (20, -8), (40, 10))
LEG_SEPARATION_MM = 240
ZONE = AcquisitionZone(center_mm=(2000.0, 0.0), radius_mm=600.0)
AHEAD = (2000, 0)


def person(center):
    x, y = center
    half = LEG_SEPARATION_MM // 2
    return tuple((x + dx, y + side + dy) for side in (-half, half) for dx, dy in LEG_OFFSETS_MM)


class FaultyDetector:
    """Real detection until a test makes it fail or take time."""

    def __init__(self, harness):
        self.harness = harness
        self.error = None
        self.delay_ns = 0

    def detect(self, frame):
        if self.error is not None:
            raise self.error
        self.harness.now_ns += self.delay_ns
        return LegPairDetector().detect(frame)


class Harness:
    def __init__(self):
        self.now_ns = 0
        self.sequence = 0
        self.session = create_session(clock_ns=lambda: self.now_ns)
        self.session.acquire(STREAM, ZONE)

    def frame(self, *people, after_ms=PERIOD_MS):
        self.now_ns += after_ms * MS
        self.sequence += 1
        points = tuple(point for center in people for point in person(center))
        return ScanFrame(STREAM, self.sequence, self.now_ns, points)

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


@pytest.fixture
def faulty(harness):
    detector = FaultyDetector(harness)
    harness.session = PerceptionSession(
        detector=detector,
        tracker_factory=StoneSoupTracker,
        clock_ns=lambda: harness.now_ns,
    )
    harness.session.acquire(STREAM, ZONE)
    return detector


@pytest.mark.parametrize("field", ["stale_timeout_ns", "stable_duration_ns"])
def test_rejects_non_positive_duration(field):
    with pytest.raises(ValueError, match=f"{field} must be from 1"):
        create_session(**{field: 0})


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


def test_scan_time_gap_is_stale_when_delivered_fast(harness):
    harness.lock()
    frame = ScanFrame(STREAM, harness.sequence + 1, harness.now_ns + 500 * MS, person(AHEAD))

    assert harness.session.observe(frame).status is TargetStatus.STALE


@pytest.mark.parametrize(("stream_id", "sequence"), [(STREAM, 1), (STREAM + 1, 100)])
def test_rejected_scan_does_not_renew_age(harness, stream_id, sequence):
    locked = harness.lock()
    harness.now_ns += 400 * MS
    frame = ScanFrame(stream_id, sequence, harness.now_ns, ())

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


def test_detector_failure_clears_lock(harness, faulty):
    harness.lock()
    faulty.error = RuntimeError("detector broke")

    with pytest.raises(RuntimeError, match="detector broke"):
        harness.see(AHEAD)

    assert harness.session.current().status is TargetStatus.LOST


def test_slow_detection_is_stale(harness, faulty):
    harness.lock()
    faulty.delay_ns = 500 * MS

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
        create_session(**{field: value})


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
    harness.session = create_session(clock_ns=lambda: harness.now_ns, diagnostics=recorder)
    harness.session.acquire(STREAM, ZONE)
    return recorder


@pytest.fixture
def faulty_recorder(harness, faulty):
    recorder = DiagnosticRecorder(timer_ns=lambda: harness.now_ns)
    harness.session = PerceptionSession(
        detector=faulty,
        tracker_factory=StoneSoupTracker,
        clock_ns=lambda: harness.now_ns,
        diagnostics=recorder,
    )
    harness.session.acquire(STREAM, ZONE)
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
    assert frame.detection.segment_count == 2
    assert frame.association.outcome is AssociationOutcome.MATCHED
    assert frame.association.filtered_position_mm == observation.position_mm
    assert frame.association.filtered_velocity_mm_s == observation.velocity_mm_s
    # The tracker receives the same candidate that the detector found.
    assert frame.association.measurements[0].position_mm == frame.detection.pairings[0].midpoint_mm
    assert frame.error is frame.record_error is None


def test_first_sighting_has_no_association(harness, recorder):
    harness.see(AHEAD)

    assert recorder.latest.detection.pairing_count == 1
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
    assert frame.detection.segment_count == 0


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

    harness.session.observe(ScanFrame(stream_id, sequence, harness.now_ns + 1, person(AHEAD)))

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
    frame = ScanFrame(STREAM, harness.sequence + 1, harness.now_ns + 500 * MS, person(AHEAD))

    harness.session.observe(frame)

    assert recorder.latest.outcome is ScanOutcome.EXPIRED
    assert recorder.latest.detection is None


def test_slow_scan_shows_duration(harness, faulty, faulty_recorder):
    harness.lock()
    faulty.delay_ns = 500 * MS

    harness.see(AHEAD)

    frame = faulty_recorder.latest
    assert frame.outcome is ScanOutcome.EXPIRED
    assert frame.processing_ns == 500 * MS


def test_failed_scan_shows_error(harness, faulty, faulty_recorder):
    harness.lock()
    faulty.error = RuntimeError("detector broke")

    with pytest.raises(RuntimeError, match="detector broke"):
        harness.see(AHEAD)

    frame = faulty_recorder.latest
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
    harness.session = create_session(clock_ns=lambda: harness.now_ns, diagnostics=recorder)
    harness.session.acquire(STREAM, ZONE)

    assert harness.lock().status is TargetStatus.LOCKED
    assert harness.see(AHEAD).status is TargetStatus.LOCKED
    assert recorder.latest.record_error == "OSError: no timer"


def test_broken_timer_keeps_scan_error(harness, faulty):
    harness.session = PerceptionSession(
        detector=faulty,
        tracker_factory=StoneSoupTracker,
        clock_ns=lambda: harness.now_ns,
        diagnostics=DiagnosticRecorder(timer_ns=broken_timer_ns),
    )
    harness.session.acquire(STREAM, ZONE)
    faulty.error = RuntimeError("detector broke")

    with pytest.raises(RuntimeError, match="detector broke"):
        harness.see(AHEAD)
