"""A parked robot must track only the confirmed person, and only while scans show them.

The scans are synthetic. Each beam starts at the map origin and returns the nearest hit
on a leg circle or on the wall behind the person.
"""

import math
from dataclasses import replace

import pytest

from nuuops_perception.app.session_factory import create_session
from nuuops_perception.model.acquisition_zone import AcquisitionZone
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.service.diagnostic_recorder import DiagnosticRecorder

STREAM_ID = 7
# The session clock and the stream time have different origins on a real robot.
CLOCK_ORIGIN_NS = 5_000_000_000_000
SCAN_PERIOD_NS = 100_000_000

BEAM_STEP_DEG = 0.5
HALF_FIELD_OF_VIEW_DEG = 90
BEAM_ANGLES_RAD = tuple(
    math.radians(-HALF_FIELD_OF_VIEW_DEG + index * BEAM_STEP_DEG)
    for index in range(round(2 * HALF_FIELD_OF_VIEW_DEG / BEAM_STEP_DEG) + 1)
)

LEG_RADIUS_MM = 55
LEG_SPACING_MM = 240
PERSON_DISTANCE_MM = 1600
WALL_DISTANCE_MM = 3000
WALL_HALF_WIDTH_MM = 2500
# The Java publisher suppresses a scan identical to the last one, so sensor jitter keeps each new.
WALL_JITTER_MM = 1

WALK_SPEED_MM_S = 400
WALK_SCANS = 20
# The filter needs some scans after a change of speed before its velocity is meaningful.
SETTLING_SCANS = 10
STANDING_SCANS = 20
STABLE_SCANS = 3
LEARNING_SCANS = 10
MISSED_SCANS = 4

# A scanner sees only the near side of each leg, so an estimate can be one radius short.
POSITION_TOLERANCE_MM = 100
WALKING_POSITION_TOLERANCE_MM = 150
WALKING_VELOCITY_TOLERANCE_MM_S = 150
STANDING_VELOCITY_TOLERANCE_MM_S = 100
STALE_GAP_NS = 10_000_000_000

ACQUISITION_ZONE = AcquisitionZone(center_mm=(PERSON_DISTANCE_MM, 0), radius_mm=400)


def leg_range_mm(angle_rad, center_mm):
    along_mm = center_mm[0] * math.cos(angle_rad) + center_mm[1] * math.sin(angle_rad)
    discriminant = along_mm**2 - (math.hypot(*center_mm) ** 2 - LEG_RADIUS_MM**2)
    if along_mm <= 0 or discriminant < 0:
        return math.inf
    return along_mm - math.sqrt(discriminant)


def wall_range_mm(angle_rad, wall_distance_mm):
    if math.cos(angle_rad) <= 0:
        return math.inf

    range_mm = wall_distance_mm / math.cos(angle_rad)
    if abs(range_mm * math.sin(angle_rad)) > WALL_HALF_WIDTH_MM:
        return math.inf
    return range_mm


def scan_points_mm(people_mm, wall_distance_mm):
    """Return the hits of one sweep. people_mm is empty when no person is in the scene."""
    legs_mm = [
        (x_mm, y_mm + side_mm)
        for x_mm, y_mm in people_mm
        for side_mm in (-LEG_SPACING_MM / 2, LEG_SPACING_MM / 2)
    ]

    points_mm = []
    for angle_rad in BEAM_ANGLES_RAD:
        leg_ranges_mm = [leg_range_mm(angle_rad, leg_mm) for leg_mm in legs_mm]
        range_mm = min([wall_range_mm(angle_rad, wall_distance_mm), *leg_ranges_mm])
        if math.isfinite(range_mm):
            points_mm.append(
                (round(range_mm * math.cos(angle_rad)), round(range_mm * math.sin(angle_rad)))
            )
    return tuple(points_mm)


class ParkedScene:
    """A session, its fake monotonic clock and the scan stream that feeds it."""

    def __init__(self, diagnostics=None, *, background_duration_ns=0, miss_tolerance_ns=0):
        self.now_ns = CLOCK_ORIGIN_NS
        self.sequence = 0
        self.points_mm = None
        self.session = create_session(
            clock_ns=lambda: self.now_ns,
            diagnostics=diagnostics,
            background_duration_ns=background_duration_ns,
            miss_tolerance_ns=miss_tolerance_ns,
        )

    def scan(self, *people_mm):
        wall_distance_mm = WALL_DISTANCE_MM + WALL_JITTER_MM * (self.sequence % 2)
        points_mm = scan_points_mm(people_mm, wall_distance_mm)
        assert points_mm != self.points_mm, "the publisher would suppress this scan"
        self.points_mm = points_mm

        frame = ScanFrame(
            stream_id=STREAM_ID,
            sequence=self.sequence,
            elapsed_ns=self.now_ns - CLOCK_ORIGIN_NS,
            points_mm=points_mm,
        )
        observation = self.session.observe(frame)
        self.sequence += 1
        self.now_ns += SCAN_PERIOD_NS
        return observation


def standing_position_mm():
    return (PERSON_DISTANCE_MM, 0)


def walking_position_mm(scan_number):
    travelled_mm = WALK_SPEED_MM_S * scan_number * SCAN_PERIOD_NS / 1_000_000_000
    return (PERSON_DISTANCE_MM, round(travelled_mm))


def assert_no_marker(observation):
    assert observation.position_mm is None
    assert observation.velocity_mm_s is None


@pytest.fixture
def locked_scene():
    scene = ParkedScene()
    scene.session.acquire(STREAM_ID, ACQUISITION_ZONE)
    for _ in range(STABLE_SCANS):
        candidate = scene.scan(standing_position_mm())
    scene.session.confirm(candidate.candidate_id)
    return scene


def test_confirmation_needs_stable_person():
    scene = ParkedScene()
    scene.session.acquire(STREAM_ID, ACQUISITION_ZONE)

    early = [scene.scan(standing_position_mm()) for _ in range(STABLE_SCANS - 1)]
    candidate = scene.scan(standing_position_mm())
    repeated = scene.scan(standing_position_mm())
    locked = scene.session.confirm(candidate.candidate_id)

    assert all(seen.status is not TargetStatus.AWAITING_CONFIRMATION for seen in early)
    assert candidate.status is TargetStatus.AWAITING_CONFIRMATION
    assert candidate.candidate_id is not None
    assert repeated.status is TargetStatus.AWAITING_CONFIRMATION
    assert repeated.candidate_id == candidate.candidate_id
    assert locked.status is TargetStatus.LOCKED
    assert locked.candidate_id == candidate.candidate_id
    assert math.dist(locked.position_mm, standing_position_mm()) <= POSITION_TOLERANCE_MM


def test_lock_follows_walk_and_stop(locked_scene):
    candidate_id = locked_scene.session.current().candidate_id

    for scan_number in range(1, WALK_SCANS + 1):
        truth_mm = walking_position_mm(scan_number)
        walking = locked_scene.scan(truth_mm)

        assert walking.status is TargetStatus.LOCKED, f"walking scan {scan_number}"
        assert walking.candidate_id == candidate_id, f"walking scan {scan_number}"
        assert math.dist(walking.position_mm, truth_mm) <= WALKING_POSITION_TOLERANCE_MM
        if scan_number > SETTLING_SCANS:
            assert walking.velocity_mm_s == pytest.approx(
                (0, WALK_SPEED_MM_S), abs=WALKING_VELOCITY_TOLERANCE_MM_S
            ), f"walking scan {scan_number}"

    stop_mm = walking_position_mm(WALK_SCANS)
    for _ in range(STANDING_SCANS):
        standing = locked_scene.scan(stop_mm)

        assert standing.status is TargetStatus.LOCKED

    assert standing.candidate_id == candidate_id
    assert math.dist(standing.position_mm, stop_mm) <= POSITION_TOLERANCE_MM
    assert standing.velocity_mm_s == pytest.approx((0, 0), abs=STANDING_VELOCITY_TOLERANCE_MM_S)


def test_departed_person_leaves_no_marker(locked_scene):
    for scan_number in range(1, WALK_SCANS + 1):
        last_seen = locked_scene.scan(walking_position_mm(scan_number))

    assert last_seen.status is TargetStatus.LOCKED

    for scan_number in range(STANDING_SCANS):
        departed = locked_scene.scan()

        assert departed.status is TargetStatus.LOST, f"empty scan {scan_number}"
        assert_no_marker(departed)
        assert_no_marker(locked_scene.session.current())


def test_returning_person_stays_lost(locked_scene):
    locked_scene.scan()

    for scan_number in range(STANDING_SCANS):
        returned = locked_scene.scan(standing_position_mm())

        assert returned.status is TargetStatus.LOST, f"return scan {scan_number}"
        assert_no_marker(returned)


def test_silent_stream_drops_marker(locked_scene):
    locked_scene.now_ns += STALE_GAP_NS

    stale = locked_scene.session.current()

    assert stale.status is TargetStatus.STALE
    assert_no_marker(stale)


def test_person_enters_furnished_room():
    # The furniture has the same shape as a person and stands in the acquisition zone. It is
    # 0.65 m from the person, because closer furniture makes the locked person ambiguous.
    furniture_mm = (PERSON_DISTANCE_MM + 100, -350)
    scene = ParkedScene(
        background_duration_ns=LEARNING_SCANS * SCAN_PERIOD_NS,
        miss_tolerance_ns=MISSED_SCANS * SCAN_PERIOD_NS,
    )
    scene.session.acquire(STREAM_ID, ACQUISITION_ZONE)
    for _ in range(2 * LEARNING_SCANS):
        assert scene.scan(furniture_mm).status is TargetStatus.ACQUIRING

    entry_mm = (PERSON_DISTANCE_MM, 300)
    for _ in range(STABLE_SCANS):
        candidate = scene.scan(furniture_mm, entry_mm)
    assert candidate.status is TargetStatus.AWAITING_CONFIRMATION
    assert math.dist(candidate.position_mm, entry_mm) <= POSITION_TOLERANCE_MM
    scene.session.confirm(candidate.candidate_id)

    # The person walks away from the furniture and is hidden for some scans.
    hidden = range(8, 8 + MISSED_SCANS)
    for scan_number in range(1, WALK_SCANS + 1):
        truth_mm = (PERSON_DISTANCE_MM, entry_mm[1] + 40 * scan_number)
        people_mm = () if scan_number in hidden else (truth_mm,)
        walking = scene.scan(furniture_mm, *people_mm)

        assert walking.status is TargetStatus.LOCKED, f"walking scan {scan_number}"
        assert (walking.measurement_age_ns > 0) is (scan_number in hidden)
        assert math.dist(walking.position_mm, truth_mm) <= WALKING_POSITION_TOLERANCE_MM


def walk_and_stop(scene):
    walk = [scene.scan(walking_position_mm(number)) for number in range(1, WALK_SCANS + 1)]
    stop_mm = walking_position_mm(WALK_SCANS)
    return walk + [scene.scan(stop_mm) for _ in range(STANDING_SCANS)]


def walk_and_leave(scene):
    walk = [scene.scan(walking_position_mm(number)) for number in range(1, WALK_SCANS + 1)]
    return [*walk, scene.scan(), scene.scan(standing_position_mm())]


def meet_second_person(scene):
    seen = [scene.scan(standing_position_mm()) for _ in range(STABLE_SCANS)]
    # The people stand on both sides of the prediction, so either one can be the target.
    return [*seen, scene.scan((PERSON_DISTANCE_MM, -250), (PERSON_DISTANCE_MM, 250))]


def fall_silent(scene):
    seen = scene.scan(standing_position_mm())
    scene.now_ns += STALE_GAP_NS
    return [seen, scene.session.current(), scene.scan(standing_position_mm())]


def resume_after_silence(scene):
    seen = scene.scan(standing_position_mm())
    scene.now_ns += STALE_GAP_NS
    return [seen, scene.scan(standing_position_mm())]


def exceed_leg_limit(scene):
    leg = ((0, 10), (20, -8), (40, -12), (60, -8), (80, 10))
    points_mm = tuple((x + index * 1000, y) for index in range(257) for x, y in leg)
    frame = ScanFrame(STREAM_ID, scene.sequence, scene.now_ns - CLOCK_ORIGIN_NS, points_mm)
    with pytest.raises(ValueError, match="257 leg segments"):
        scene.session.observe(frame)
    return [scene.session.current()]


def run_acquisition(scene, scenario):
    """Return each observation. A candidate ID is random, so replace it by its first use."""
    observations = [scene.session.acquire(STREAM_ID, ACQUISITION_ZONE)]
    observations += [scene.scan(standing_position_mm()) for _ in range(STABLE_SCANS)]
    observations.append(scene.session.confirm(observations[-1].candidate_id))
    assert observations[-1].status is TargetStatus.LOCKED
    observations += scenario(scene)

    names = {None: None}
    for observation in observations:
        names.setdefault(observation.candidate_id, f"candidate-{len(names)}")
    return [replace(seen, candidate_id=names[seen.candidate_id]) for seen in observations]


@pytest.mark.parametrize("capacity", [1, 100])
@pytest.mark.parametrize(
    ("scenario", "final_status"),
    [
        (walk_and_stop, TargetStatus.LOCKED),
        (walk_and_leave, TargetStatus.LOST),
        (meet_second_person, TargetStatus.AMBIGUOUS),
        (fall_silent, TargetStatus.STALE),
        (resume_after_silence, TargetStatus.STALE),
        (exceed_leg_limit, TargetStatus.LOST),
    ],
)
def test_diagnostics_do_not_change_tracking(scenario, final_status, capacity):
    recorder = DiagnosticRecorder(capacity=capacity)

    without = run_acquisition(ParkedScene(), scenario)
    with_diagnostics = run_acquisition(ParkedScene(recorder), scenario)

    assert without[-1].status is final_status
    assert with_diagnostics == without
    assert 1 <= len(recorder.frames) <= capacity
    assert recorder.latest.record_error is None


def test_broken_diagnostics_keep_the_lock(monkeypatch):
    def fail(*_):
        raise ZeroDivisionError

    without = run_acquisition(ParkedScene(), walk_and_stop)
    for name in (
        "detection.leg_pair_detector._describe_segments",
        "tracking.stone_soup_tracker._describe_association",
    ):
        monkeypatch.setattr(f"nuuops_perception.{name}", fail)
    recorder = DiagnosticRecorder()

    assert run_acquisition(ParkedScene(recorder), walk_and_stop) == without
    assert recorder.latest.record_error.startswith("ZeroDivisionError")


def test_diagnostics_follow_the_walk():
    recorder = DiagnosticRecorder()
    scene = ParkedScene(recorder)
    run_acquisition(scene, walk_and_stop)

    assert [frame.sequence for frame in recorder.frames] == list(range(scene.sequence))
    for scan_number, frame in enumerate(recorder.frames[STABLE_SCANS:][:WALK_SCANS], start=1):
        truth_mm = walking_position_mm(scan_number)
        association = frame.association
        measured_mm = association.measurements[0].position_mm

        assert math.dist(measured_mm, truth_mm) <= POSITION_TOLERANCE_MM
        assert math.dist(association.filtered_position_mm, truth_mm) <= (
            WALKING_POSITION_TOLERANCE_MM
        )
