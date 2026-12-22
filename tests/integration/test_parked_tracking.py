"""A parked robot must track only the confirmed person, and only while scans show them.

The scans are synthetic. Each beam starts at the map origin and returns the nearest hit
on a leg circle or on the wall behind the person.
"""

import math

import pytest

from nuuops_perception.app.session_factory import create_session
from nuuops_perception.model.acquisition_zone import AcquisitionZone
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.model.target_status import TargetStatus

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


def scan_points_mm(person_mm, wall_distance_mm):
    """Return the hits of one sweep. person_mm is None when the person is not in the scene."""
    legs_mm = []
    if person_mm is not None:
        x_mm, y_mm = person_mm
        legs_mm = [(x_mm, y_mm - LEG_SPACING_MM / 2), (x_mm, y_mm + LEG_SPACING_MM / 2)]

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

    def __init__(self):
        self.now_ns = CLOCK_ORIGIN_NS
        self.sequence = 0
        self.points_mm = None
        self.session = create_session(clock_ns=lambda: self.now_ns)

    def scan(self, person_mm):
        wall_distance_mm = WALL_DISTANCE_MM + WALL_JITTER_MM * (self.sequence % 2)
        points_mm = scan_points_mm(person_mm, wall_distance_mm)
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
        departed = locked_scene.scan(None)

        assert departed.status is TargetStatus.LOST, f"empty scan {scan_number}"
        assert_no_marker(departed)
        assert_no_marker(locked_scene.session.current())


def test_returning_person_stays_lost(locked_scene):
    locked_scene.scan(None)

    for scan_number in range(STANDING_SCANS):
        returned = locked_scene.scan(standing_position_mm())

        assert returned.status is TargetStatus.LOST, f"return scan {scan_number}"
        assert_no_marker(returned)


def test_silent_stream_drops_marker(locked_scene):
    locked_scene.now_ns += STALE_GAP_NS

    stale = locked_scene.session.current()

    assert stale.status is TargetStatus.STALE
    assert_no_marker(stale)
