"""A watch must say what it sees, and must not show a person from an old background."""

from dataclasses import replace

import pytest
from test_perception_session import AHEAD, MS, PERIOD_MS, POSE, STREAM, ZONE, Harness

from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.parked_place import ParkedPlace
from nuuops_perception.model.position_source import PositionSource
from nuuops_perception.model.search_state import SearchState
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.service.background_memory import BackgroundMemory
from nuuops_perception.service.perception_session import PerceptionSession
from nuuops_perception.service.scan_background import PERSON_RADIUS_MM
from nuuops_perception.tracking.stone_soup_tracker import StoneSoupTracker

PLACE = ParkedPlace("nuusku", "stop-1")
CHAIR = (2300, 300)
LEARNING_SCANS = 3
GAP_MS = 600
STALE_MS = 500
LATE_MS = 600
UNSTABLE = TargetObservation(TargetStatus.ACQUIRING, search_state=SearchState.ONE_UNSTABLE)
LEARNING = TargetObservation(TargetStatus.ACQUIRING, search_state=SearchState.LEARNING)
IN_TOLERANCE = LaserPose(30, 0, 0.3)
MOVED = LaserPose(60, 0, 0.0)
NEXT_PLACE = ParkedPlace("nuusku", "stop-2")
# In the zone, with every point more than PERSON_RADIUS_MM from a person at AHEAD.
BOX = (AHEAD[0] + round(PERSON_RADIUS_MM) + 140, 0)
FAR_AHEAD = (AHEAD[0] - round(PERSON_RADIUS_MM) - 140, 0)


class WatchHarness(Harness):
    """A harness whose session watches a parked place. Sessions share one memory."""

    def __init__(self):
        self.backgrounds = BackgroundMemory()
        super().__init__()
        self.watch()

    def watch(self, place=PLACE):
        self.session = PerceptionSession(
            detector_factory=lambda: self.make_detector(None),
            tracker_factory=StoneSoupTracker,
            clock_ns=lambda: self.now_ns,
            background_duration_ns=LEARNING_SCANS * PERIOD_MS * MS,
            miss_tolerance_ns=2 * PERIOD_MS * MS,
            backgrounds=self.backgrounds,
        )
        return self.session.watch(STREAM, ZONE, place)

    def see_from(self, pose, *people):
        return self.session.observe(replace(self.frame(*people), laser_pose=pose))

    def learn(self, *people):
        for _ in range(LEARNING_SCANS):
            assert self.see(*people) == LEARNING

    def see_late(self, *people):
        """Process a scan whose detection takes longer than the scan stays fresh."""
        self.detector_delay_ns = LATE_MS * MS
        try:
            return self.see(*people)
        finally:
            self.detector_delay_ns = 0

    def see_after_gap(self, *people):
        """Process a scan that came at once, but that is late in the time of the stream."""
        frame = self.frame(*people)
        return self.session.observe(replace(frame, elapsed_ns=frame.elapsed_ns + GAP_MS * MS))

    def watched_proposal(self):
        self.learn()
        return self.propose()

    def lock_and_leave(self, *people):
        """Lock the person at AHEAD, then open no new watch. A broken call ends like this."""
        locked = self.session.confirm(self.watched_proposal().candidate_id)
        assert locked.status is TargetStatus.LOCKED
        for person_mm in people:
            assert self.see(person_mm).status is TargetStatus.LOCKED


@pytest.fixture
def harness():
    return WatchHarness()


def test_watch_learns_from_its_start(harness):
    assert harness.watch() == LEARNING
    assert harness.session.current() == LEARNING
    harness.learn(AHEAD)


@pytest.mark.parametrize(
    ("people", "expected"),
    [
        ((), SearchState.NOBODY),
        (((5000, 0),), SearchState.NOBODY),
        ((AHEAD,), SearchState.ONE_UNSTABLE),
        (((2000, -400), (2000, 400)), SearchState.SEVERAL),
    ],
)
def test_watch_says_who_is_in_the_zone(harness, people, expected):
    harness.learn()

    observation = harness.see(*people)

    assert (observation.status, observation.search_state) == (TargetStatus.ACQUIRING, expected)


def test_missed_scan_keeps_the_unstable_person(harness):
    harness.learn()
    harness.see(AHEAD)

    assert harness.see().search_state is SearchState.ONE_UNSTABLE


def test_candidate_has_no_search_state(harness):
    observation = harness.watched_proposal()

    assert observation.status is TargetStatus.AWAITING_CONFIRMATION
    assert observation.search_state is None


def test_second_person_ends_the_candidate_and_the_watch_goes_on(harness):
    harness.watched_proposal()

    assert harness.see(AHEAD, (2000, 590)).search_state is SearchState.SEVERAL
    assert harness.propose().status is TargetStatus.AWAITING_CONFIRMATION


def test_search_without_a_watch_has_no_search_state(harness):
    harness.session.acquire(STREAM, ZONE)

    assert harness.see(AHEAD) == TargetObservation(TargetStatus.ACQUIRING)


def test_next_watch_at_the_place_does_not_learn_again(harness):
    harness.learn(CHAIR)
    harness.see(CHAIR)
    harness.watch()

    assert harness.see(CHAIR).search_state is SearchState.NOBODY
    harness.see(CHAIR, AHEAD)
    harness.see(CHAIR, AHEAD)
    assert harness.see(CHAIR, AHEAD).status is TargetStatus.AWAITING_CONFIRMATION


def test_next_watch_at_another_place_learns_again(harness):
    harness.learn()
    harness.see()
    harness.watch(ParkedPlace("nuusku", "stop-2"))

    assert harness.see() == LEARNING


def test_unfinished_learning_is_not_kept(harness):
    harness.see()
    harness.watch()

    harness.learn()


def test_pose_noise_keeps_the_candidate(harness):
    candidate_id = harness.watched_proposal().candidate_id

    assert harness.see_from(IN_TOLERANCE, AHEAD).candidate_id == candidate_id


def test_changed_pose_drops_the_candidate_and_learns_again(harness):
    old = harness.watched_proposal()
    detector_count = len(harness.detectors)

    assert harness.see_from(MOVED, AHEAD) == LEARNING
    assert harness.session.confirm(old.candidate_id) == LEARNING
    # The old detector remembers scans from the old pose.
    assert len(harness.detectors) == detector_count + 1

    for _ in range(LEARNING_SCANS - 1):
        assert harness.see_from(MOVED) == LEARNING
    assert harness.see_from(MOVED).search_state is SearchState.NOBODY


def test_slow_drift_is_measured_from_the_learned_pose(harness):
    harness.learn()

    for x_mm in (20, 40):
        assert harness.see_from(LaserPose(x_mm, 0, 0.0)).search_state is SearchState.NOBODY
    assert harness.see_from(MOVED) == LEARNING


def test_pose_change_while_learning_starts_the_learning_again(harness):
    harness.see()
    harness.see()

    for _ in range(LEARNING_SCANS):
        assert harness.see_from(MOVED) == LEARNING
    assert harness.see_from(MOVED).search_state is SearchState.NOBODY


def test_lock_does_not_check_the_pose(harness):
    candidate_id = harness.watched_proposal().candidate_id
    assert harness.session.confirm(candidate_id).status is TargetStatus.LOCKED

    assert harness.see_from(MOVED, AHEAD).status is TargetStatus.LOCKED


def test_missing_scans_drop_the_candidate_only(harness):
    """The caller knows if it waits for a scan or for the core, so the caller ends the watch."""
    harness.watched_proposal()
    harness.now_ns += STALE_MS * MS

    assert harness.session.current() == UNSTABLE
    assert harness.session.current() == UNSTABLE


def see_old(harness, *people):
    return harness.session.observe(harness.frame(*people), age_ns=STALE_MS * MS)


@pytest.mark.parametrize(
    "see", [WatchHarness.see_late, WatchHarness.see_after_gap, see_old], ids=["slow", "gap", "old"]
)
def test_late_scan_drops_the_candidate_and_the_watch_goes_on(harness, see):
    old_id = harness.watched_proposal().candidate_id

    assert see(harness, AHEAD) == UNSTABLE
    assert harness.session.confirm(old_id) == UNSTABLE


@pytest.mark.parametrize("see", [WatchHarness.see_late, see_old], ids=["slow", "old"])
def test_next_fresh_scans_give_a_new_candidate(harness, see):
    old_id = harness.watched_proposal().candidate_id
    see(harness, AHEAD)

    # The late scan is no evidence, so the person must be stable from the start again.
    assert harness.see(AHEAD) == UNSTABLE
    assert harness.see(AHEAD) == UNSTABLE
    proposed = harness.see(AHEAD)

    assert proposed.status is TargetStatus.AWAITING_CONFIRMATION
    assert proposed.candidate_id != old_id


def test_late_scan_tells_what_the_search_sees_and_keeps_the_background(harness):
    harness.learn(CHAIR)

    assert harness.see_late(CHAIR).search_state is SearchState.NOBODY
    assert harness.see_late(CHAIR, (2000, -400), (2000, 400)).search_state is SearchState.SEVERAL
    assert harness.see(CHAIR).search_state is SearchState.NOBODY


def test_late_scan_does_not_stop_the_learning(harness):
    assert see_old(harness) == LEARNING
    assert harness.see() == LEARNING


def test_candidate_of_an_old_scan_cannot_be_locked(harness):
    candidate_id = harness.watched_proposal().candidate_id
    harness.now_ns += STALE_MS * MS

    assert harness.session.confirm(candidate_id) == UNSTABLE


@pytest.mark.parametrize(
    "see", [WatchHarness.see_late, WatchHarness.see_after_gap, see_old], ids=["slow", "gap", "old"]
)
def test_late_scan_ends_a_locked_target(harness, see):
    harness.session.confirm(harness.watched_proposal().candidate_id)

    assert see(harness, AHEAD) == TargetObservation(TargetStatus.STALE)


def test_dropped_candidate_is_logged_with_the_time_of_its_scan(harness, caplog):
    harness.watched_proposal()

    with caplog.at_level("INFO"):
        harness.see_late(AHEAD)
        harness.see_late(AHEAD)

    assert [record.getMessage() for record in caplog.records] == [
        f"the candidate is too old: its scan is {LATE_MS} ms old, the search took {LATE_MS} ms"
    ]


def test_gap_that_drops_a_candidate_is_logged(harness, caplog):
    harness.watched_proposal()

    with caplog.at_level("INFO"):
        harness.see_after_gap(AHEAD)

    assert [record.getMessage() for record in caplog.records] == [
        f"the scans have a gap of {GAP_MS + PERIOD_MS} ms"
    ]


@pytest.mark.parametrize("status", [TargetStatus.IDLE, TargetStatus.LOST])
def test_only_a_search_can_have_a_search_state(status):
    with pytest.raises(ValueError, match="search_state"):
        TargetObservation(status, search_state=SearchState.NOBODY)


def test_search_state_must_be_the_enum():
    with pytest.raises(TypeError, match="search_state"):
        TargetObservation(TargetStatus.ACQUIRING, search_state="nobody")


def test_watch_pose_is_the_pose_of_the_harness():
    # The tolerance tests above count from this pose.
    assert LaserPose(0, 0, 0.0) == POSE


def test_ambiguous_end_logs_the_persons_near_the_target(harness, caplog):
    harness.session.confirm(harness.watched_proposal().candidate_id)

    with caplog.at_level("INFO"):
        assert harness.see(AHEAD, (2000, 600)).status is TargetStatus.AMBIGUOUS

    assert "(2000, -2) score 0.95" in caplog.text
    assert "(2000, 598) score 0.95" in caplog.text


def test_learned_surroundings_are_logged_once(harness, caplog):
    with caplog.at_level("INFO"):
        harness.learn()
        harness.see()
        harness.see()

    assert [record.getMessage() for record in caplog.records] == [
        "robot nuusku: the surroundings of 'stop-1' are learned"
    ]


def test_reused_surroundings_are_logged(harness, caplog):
    harness.learn()
    harness.see()
    harness.watch()

    with caplog.at_level("INFO"):
        harness.see()
        harness.see()

    assert [record.getMessage() for record in caplog.records] == [
        "robot nuusku: the surroundings of 'stop-1' are known from an earlier watch"
    ]


@pytest.mark.parametrize(
    ("people", "seen"),
    [
        ((), "Nearest of 0 persons: none"),
        (((3500, 0),), "Nearest of 1 persons: (3500, -2) score 0.95"),
    ],
)
def test_lost_target_is_logged_with_what_the_detector_saw(harness, caplog, people, seen):
    """The log must tell a person that was not detected from one that did not match."""
    harness.session.confirm(harness.watched_proposal().candidate_id)

    with caplog.at_level("INFO"):
        while harness.see(*people).status is TargetStatus.LOCKED:
            pass

    assert [record.getMessage() for record in caplog.records] == [
        f"the target had no match for {3 * PERIOD_MS} ms, expected near (2000, -2). {seen}"
    ]


def test_gap_that_ends_a_target_is_logged(harness, caplog):
    harness.session.confirm(harness.watched_proposal().candidate_id)

    with caplog.at_level("INFO"):
        assert harness.see_after_gap(AHEAD).status is TargetStatus.STALE

    assert [record.getMessage() for record in caplog.records] == [
        f"the scans have a gap of {GAP_MS + PERIOD_MS} ms"
    ]


def test_person_who_stands_still_after_the_lock_is_found_again(harness):
    """The robot stops 0.8 m from a person, so a new watch learns with the person in view."""
    harness.lock_and_leave()

    harness.watch(NEXT_PLACE)
    harness.learn(AHEAD)
    assert harness.propose().status is TargetStatus.AWAITING_CONFIRMATION

    harness.watch(NEXT_PLACE)
    assert harness.propose().status is TargetStatus.AWAITING_CONFIRMATION


def test_last_person_is_found_again_from_another_robot_position(harness):
    """The kept position is in the map frame, so it stays correct after the robot moved."""
    harness.lock_and_leave()
    next_pose = LaserPose(700, 300, 90.0)

    harness.watch(NEXT_PLACE)
    for _ in range(LEARNING_SCANS):
        assert harness.see_from(next_pose, AHEAD) == LEARNING

    assert harness.see_from(next_pose, AHEAD).search_state is SearchState.ONE_UNSTABLE


def test_known_background_does_not_hide_the_last_person(harness):
    """The person was locked where the kept background has an object."""
    harness.learn(AHEAD)
    assert harness.see(AHEAD).search_state is SearchState.NOBODY
    harness.backgrounds.remember_person(PLACE.robot_id, AHEAD)
    harness.watch()

    assert harness.propose().status is TargetStatus.AWAITING_CONFIRMATION


@pytest.mark.parametrize(
    "end", [WatchHarness.see_late, WatchHarness.see_after_gap], ids=["slow", "gap"]
)
def test_person_is_found_again_after_a_stale_lock(harness, end):
    harness.lock_and_leave()
    assert end(harness, AHEAD).status is TargetStatus.STALE

    harness.watch(NEXT_PLACE)
    harness.learn(AHEAD)

    assert harness.propose().status is TargetStatus.AWAITING_CONFIRMATION


def test_predicted_positions_are_not_remembered(harness):
    harness.lock_and_leave((2100, 0), (2200, 0))
    measured_mm = harness.backgrounds.last_person_mm(PLACE.robot_id)
    predicted = harness.see()

    assert predicted.position_source is PositionSource.PREDICTED
    assert predicted.position_mm != measured_mm
    assert harness.backgrounds.last_person_mm(PLACE.robot_id) == measured_mm


def test_each_measured_scan_of_the_lock_moves_the_remembered_position(harness):
    harness.lock_and_leave()
    observation = harness.see((2100, 0))

    assert observation.position_source is PositionSource.MEASURED
    assert harness.backgrounds.last_person_mm(PLACE.robot_id) == observation.position_mm


def test_person_who_was_not_locked_is_not_remembered(harness):
    harness.watched_proposal()
    harness.watch(NEXT_PLACE)
    harness.learn(AHEAD)

    assert harness.see(AHEAD).search_state is SearchState.NOBODY


def test_objects_away_from_the_last_person_are_learned(harness):
    harness.lock_and_leave()
    harness.watch(NEXT_PLACE)
    harness.learn(AHEAD, BOX)

    harness.see(AHEAD, BOX)
    harness.see(AHEAD, BOX)
    assert harness.see(AHEAD, BOX).status is TargetStatus.AWAITING_CONFIRMATION


def test_next_lock_replaces_the_last_person(harness):
    harness.lock_and_leave()
    harness.watch()
    for _ in range(3):
        proposed = harness.see(FAR_AHEAD)
    assert harness.session.confirm(proposed.candidate_id).status is TargetStatus.LOCKED

    harness.watch(NEXT_PLACE)
    harness.learn(AHEAD)

    assert harness.see(AHEAD).search_state is SearchState.NOBODY


def test_other_robot_does_not_use_the_last_person(harness):
    harness.lock_and_leave()
    harness.watch(ParkedPlace("other", "stop-1"))
    harness.learn(AHEAD)

    assert harness.see(AHEAD).search_state is SearchState.NOBODY


def test_area_of_the_last_person_is_logged_once(harness, caplog):
    harness.lock_and_leave()
    harness.watch()

    with caplog.at_level("INFO"):
        harness.see()
        harness.see()

    assert [record.getMessage() for record in caplog.records] == [
        "robot nuusku: the surroundings of 'stop-1' are known from an earlier watch",
        f"robot nuusku: a person was last locked at (2000, -2), so the points within"
        f" {PERSON_RADIUS_MM:.0f} mm stay visible",
    ]
