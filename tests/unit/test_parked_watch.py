"""A watch must say what it sees, and must not show a person from an old background."""

from dataclasses import replace

import pytest
from test_perception_session import AHEAD, MS, PERIOD_MS, POSE, STREAM, ZONE, Harness

from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.parked_place import ParkedPlace
from nuuops_perception.model.search_state import SearchState
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.service.background_memory import BackgroundMemory
from nuuops_perception.service.perception_session import PerceptionSession
from nuuops_perception.tracking.stone_soup_tracker import StoneSoupTracker

PLACE = ParkedPlace("nuusku", "stop-1")
CHAIR = (2300, 300)
LEARNING_SCANS = 3
GAP_MS = 600
LEARNING = TargetObservation(TargetStatus.ACQUIRING, search_state=SearchState.LEARNING)
IN_TOLERANCE = LaserPose(30, 0, 0.3)
MOVED = LaserPose(60, 0, 0.0)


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

    def watched_proposal(self):
        self.learn()
        return self.propose()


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


def test_missing_scans_end_the_watch(harness):
    harness.learn()
    harness.now_ns += 500 * MS

    assert harness.session.current() == TargetObservation(TargetStatus.STALE)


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


def test_lost_target_is_logged_with_the_time_without_a_match(harness, caplog):
    harness.session.confirm(harness.watched_proposal().candidate_id)

    with caplog.at_level("INFO"):
        while harness.see().status is TargetStatus.LOCKED:
            pass

    assert [record.getMessage() for record in caplog.records] == [
        f"the target had no match for {3 * PERIOD_MS} ms"
    ]


def test_gap_in_the_scans_is_logged(harness, caplog):
    harness.see()
    frame = harness.frame()
    late = replace(frame, elapsed_ns=frame.elapsed_ns + GAP_MS * MS)

    with caplog.at_level("INFO"):
        assert harness.session.observe(late).status is TargetStatus.STALE

    assert [record.getMessage() for record in caplog.records] == [
        f"the scans have a gap of {GAP_MS + PERIOD_MS} ms"
    ]
