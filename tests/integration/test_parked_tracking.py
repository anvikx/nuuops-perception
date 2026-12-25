"""A parked robot must track only the confirmed person, and only while scans show them.

The scans are synthetic. Most tests place each person exactly and need no weights. The tests
with the real network show that it holds a synthetic person, not that it holds a real one.
"""

import math
from dataclasses import replace

import pytest

from nuuops_perception.app.session_factory import create_session
from nuuops_perception.detection.beam_grid import BEAM_STEP_DEG, FIRST_BEAM_DEG
from nuuops_perception.model.acquisition_zone import AcquisitionZone
from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.service.diagnostic_recorder import DiagnosticRecorder
from synthetic_room import (
    LEGS_ACROSS,
    LEGS_IN_LINE,
    SCAN_PERIOD_NS,
    WALL_MM,
    PlacedNetwork,
    WallPersonNetwork,
    needs_weights,
    room_map_mm,
    room_points_mm,
)

STREAM_ID = 7
POSE = LaserPose(0, 0, 0.0)
# The session clock and the stream time have different origins on a real robot.
CLOCK_ORIGIN_NS = 5_000_000_000_000
PERSON_DISTANCE_MM = 1600
WALL_DISTANCE_MM = 3000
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

POSITION_TOLERANCE_MM = 100
WALKING_POSITION_TOLERANCE_MM = 150
WALKING_VELOCITY_TOLERANCE_MM_S = 150
STANDING_VELOCITY_TOLERANCE_MM_S = 100
STALE_GAP_NS = 10_000_000_000

NS_PER_S = 1_000_000_000
LEARNING_NS = 3 * NS_PER_S
HOLD_NS = 10 * NS_PER_S
MAX_PROPOSAL_SCANS = 20
# The miss limit of 500 ms, and at most two scan periods to see that it has passed.
MAX_LOST_DELAY_NS = 700_000_000

# This beam passes the target and meets the wall at y = 400.
NEAR_WALL_MM = 2200
NEAR_WALL_BEAM = round(
    (math.degrees(math.atan2(400, NEAR_WALL_MM)) - FIRST_BEAM_DEG) / BEAM_STEP_DEG
)

ACQUISITION_ZONE = AcquisitionZone(center_mm=(PERSON_DISTANCE_MM, 0), radius_mm=400)


class ParkedScene:
    """A session, its fake monotonic clock and the scan stream that feeds it."""

    def __init__(
        self,
        diagnostics=None,
        *,
        network=None,
        wall_mm=WALL_DISTANCE_MM,
        leg_axis=LEGS_ACROSS,
        map_points_mm=None,
        **limits_ns,
    ):
        self.now_ns = CLOCK_ORIGIN_NS
        self.sequence = 0
        self.points_mm = None
        self.wall_mm = wall_mm
        self.leg_axis = leg_axis
        self.placed_network = network if isinstance(network, PlacedNetwork) else PlacedNetwork()
        self.session = create_session(
            network or self.placed_network,
            map_points_mm=map_points_mm,
            clock_ns=lambda: self.now_ns,
            diagnostics=diagnostics,
            **{"background_duration_ns": 0, "miss_tolerance_ns": 0, **limits_ns},
        )

    def scan(self, *people_mm):
        self.placed_network.people_mm = people_mm
        wall_mm = self.wall_mm + WALL_JITTER_MM * (self.sequence % 2)
        points_mm = room_points_mm(*people_mm, wall_mm=wall_mm, leg_axis=self.leg_axis)
        assert points_mm != self.points_mm, "the publisher would suppress this scan"
        self.points_mm = points_mm

        frame = ScanFrame(
            stream_id=STREAM_ID,
            sequence=self.sequence,
            elapsed_ns=self.now_ns - CLOCK_ORIGIN_NS,
            points_mm=points_mm,
            laser_pose=POSE,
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
    # The network reports the furniture as a person, and it stands in the acquisition zone. It
    # is 0.86 m from the person, because closer furniture makes the locked person ambiguous.
    furniture_mm = (PERSON_DISTANCE_MM + 100, -450)
    zone = AcquisitionZone(center_mm=(PERSON_DISTANCE_MM, 0), radius_mm=500)
    scene = ParkedScene(
        background_duration_ns=LEARNING_SCANS * SCAN_PERIOD_NS,
        miss_tolerance_ns=MISSED_SCANS * SCAN_PERIOD_NS,
    )
    scene.session.acquire(STREAM_ID, zone)
    for _ in range(2 * LEARNING_SCANS):
        assert scene.scan(furniture_mm).status is TargetStatus.ACQUIRING

    entry_mm = (PERSON_DISTANCE_MM, 400)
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
    # The people stand on both sides of the target, so either one can be the target.
    return [*seen, scene.scan((PERSON_DISTANCE_MM, -300), (PERSON_DISTANCE_MM, 300))]


def stand_still(scene):
    return [scene.scan(standing_position_mm()) for _ in range(STANDING_SCANS)]


def acquire_near_wall_person(map_points_mm):
    """The wall person is outside the acquisition zone and 721 mm from the target."""
    scene = ParkedScene(
        network=WallPersonNetwork(NEAR_WALL_BEAM),
        wall_mm=NEAR_WALL_MM,
        map_points_mm=map_points_mm,
    )
    return run_acquisition(scene, stand_still)


def test_wall_person_near_the_target_ends_the_lock_without_a_map():
    assert acquire_near_wall_person(None)[-1].status is TargetStatus.AMBIGUOUS


def test_map_keeps_the_lock_next_to_a_wall_person():
    seen = acquire_near_wall_person(room_map_mm(NEAR_WALL_MM))

    assert seen[-1].status is TargetStatus.LOCKED
    assert math.dist(seen[-1].position_mm, standing_position_mm()) <= POSITION_TOLERANCE_MM


def test_wall_person_in_the_zone_is_not_proposed_with_a_map():
    wall_person_mm = (NEAR_WALL_MM, 400)
    zone = AcquisitionZone(center_mm=wall_person_mm, radius_mm=400)

    def acquire(map_points_mm):
        network = WallPersonNetwork(NEAR_WALL_BEAM)
        scene = ParkedScene(network=network, wall_mm=NEAR_WALL_MM, map_points_mm=map_points_mm)
        scene.session.acquire(STREAM_ID, zone)
        return [scene.scan().status for _ in range(2 * STABLE_SCANS)][-1]

    assert acquire(None) is TargetStatus.AWAITING_CONFIRMATION
    assert acquire(room_map_mm(NEAR_WALL_MM)) is TargetStatus.ACQUIRING


def test_second_person_in_open_space_is_still_ambiguous_with_a_map():
    """The filter must not turn off the protection against a change of person."""
    scene = ParkedScene(map_points_mm=room_map_mm(WALL_DISTANCE_MM))

    assert run_acquisition(scene, meet_second_person)[-1].status is TargetStatus.AMBIGUOUS


def test_person_250_mm_from_a_wall_keeps_the_lock_with_a_map():
    wall_mm = PERSON_DISTANCE_MM + 250
    scene = ParkedScene(wall_mm=wall_mm, map_points_mm=room_map_mm(wall_mm))

    assert run_acquisition(scene, stand_still)[-1].status is TargetStatus.LOCKED


def fall_silent(scene):
    seen = scene.scan(standing_position_mm())
    scene.now_ns += STALE_GAP_NS
    return [seen, scene.session.current(), scene.scan(standing_position_mm())]


def resume_after_silence(scene):
    seen = scene.scan(standing_position_mm())
    scene.now_ns += STALE_GAP_NS
    return [seen, scene.scan(standing_position_mm())]


def fail_to_detect(scene):
    scene.placed_network.error = RuntimeError("the network failed")
    with pytest.raises(RuntimeError, match="the network failed"):
        scene.scan(standing_position_mm())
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
        (fail_to_detect, TargetStatus.LOST),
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
        "detection.dr_spaam_detector._describe_detection",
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


class HeldPerson:
    """A person that the real network found in an empty room and the operator confirmed."""

    def __init__(self, network, position_mm, leg_axis=LEGS_ACROSS):
        self.scene = ParkedScene(
            network=network,
            wall_mm=WALL_MM,
            leg_axis=leg_axis,
            background_duration_ns=LEARNING_NS,
            miss_tolerance_ns=500_000_000,
        )
        self.start_mm = position_mm
        session = self.scene.session
        session.acquire(STREAM_ID, AcquisitionZone(center_mm=position_mm, radius_mm=400))
        # One scan more than the learning time, because the first scan starts that time.
        for _ in range(LEARNING_NS // SCAN_PERIOD_NS + 2):
            assert self.scene.scan().status is TargetStatus.ACQUIRING

        for _ in range(MAX_PROPOSAL_SCANS):
            seen = self.scene.scan(position_mm)
            if seen.status is TargetStatus.AWAITING_CONFIRMATION:
                break
        assert session.confirm(seen.candidate_id).status is TargetStatus.LOCKED

    def assert_held(self, position_at_mm):
        """Scan for HOLD_NS. position_at_mm gives the position for a part 0 to 1 of the time."""
        scan_count = HOLD_NS // SCAN_PERIOD_NS + 1
        for index in range(1, scan_count + 1):
            truth_mm = position_at_mm(index / scan_count)
            seen = self.scene.scan(truth_mm)

            assert seen.status is TargetStatus.LOCKED, f"scan {index} at {truth_mm}"
            error_mm = math.dist(seen.position_mm, truth_mm)
            assert error_mm <= WALKING_POSITION_TOLERANCE_MM, f"scan {index} at {truth_mm}"

    def meet(self, second_person_path_mm):
        """Return the result of each scan of the held person and a second one on the path."""
        return [(at_mm, self.scene.scan(self.start_mm, at_mm)) for at_mm in second_person_path_mm]


def straight_path_mm(start_mm, end_mm, speed_mm_s):
    step_count = round(math.dist(start_mm, end_mm) / speed_mm_s * NS_PER_S / SCAN_PERIOD_NS)
    return [
        tuple(a + (b - a) * step / step_count for a, b in zip(start_mm, end_mm, strict=True))
        for step in range(step_count + 1)
    ]


@needs_weights
def test_holds_walk_away(real_network):
    person = HeldPerson(real_network, (1500.0, 0.0))

    person.assert_held(lambda part: (1500.0 + 1500.0 * part, 0.0))


@needs_weights
def test_holds_walk_across(real_network):
    person = HeldPerson(real_network, (3000.0, -1500.0))

    person.assert_held(lambda part: (3000.0, -1500.0 + 3000.0 * part))


@needs_weights
@pytest.mark.parametrize("distance_mm", [2000.0, 3000.0])
def test_holds_side_on(real_network, distance_mm):
    # The near leg hides the far leg.
    person = HeldPerson(real_network, (distance_mm, 0.0), leg_axis=LEGS_IN_LINE)

    person.assert_held(lambda _: (distance_mm, 0.0))


@needs_weights
def test_second_person_ambiguous(real_network):
    person = HeldPerson(real_network, (2000.0, 0.0))
    approach_mm = straight_path_mm((2000.0, 2000.0), (2000.0, 600.0), speed_mm_s=1000)

    seen = person.meet(approach_mm + [approach_mm[-1]] * STANDING_SCANS)

    assert seen[-1][1].status is TargetStatus.AMBIGUOUS
    for _, found in seen:
        if found.status is TargetStatus.LOCKED:
            assert math.dist(found.position_mm, person.start_mm) <= WALKING_POSITION_TOLERANCE_MM


@needs_weights
@pytest.mark.parametrize("speed_mm_s", [400, 1000, 1500])
@pytest.mark.parametrize("behind_mm", [150.0, 300.0, 450.0, 600.0])
def test_person_passes_behind(real_network, behind_mm, speed_mm_s):
    person = HeldPerson(real_network, (2000.0, 0.0))
    x_mm = 2000.0 + behind_mm

    seen = person.meet(straight_path_mm((x_mm, -1800.0), (x_mm, 1800.0), speed_mm_s))

    # Two close people can be one detection between them, so the lock must end before that.
    assert seen[-1][1].status is TargetStatus.AMBIGUOUS
    for _, found in seen:
        if found.status is TargetStatus.LOCKED:
            assert math.dist(found.position_mm, person.start_mm) <= WALKING_POSITION_TOLERANCE_MM


@needs_weights
def test_person_leaves(real_network):
    person = HeldPerson(real_network, (2000.0, 0.0))
    left_ns = person.scene.now_ns

    while (seen := person.scene.scan()).status is TargetStatus.LOCKED:
        assert math.dist(seen.position_mm, person.start_mm) <= WALKING_POSITION_TOLERANCE_MM
        assert person.scene.now_ns - left_ns <= MAX_LOST_DELAY_NS

    assert seen.status is TargetStatus.LOST
    assert_no_marker(seen)
