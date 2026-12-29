"""A background is valid only for the place and the laser pose where it was learned."""

import pytest

from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.parked_place import ParkedPlace
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.service.background_memory import MAX_ROBOTS, BackgroundMemory
from nuuops_perception.service.place_background import PlaceBackground

DURATION_NS = 300_000_000
PLACE = ParkedPlace("nuusku", "stop-1")
POSE = LaserPose(1000, -2000, 179.9)
CHAIR = (1500, 0)
PERSON = (2500, 0)


def scan(elapsed_ns, *points_mm):
    return ScanFrame(1, elapsed_ns, elapsed_ns, points_mm, POSE)


def learned(place=PLACE):
    background = PlaceBackground(place, POSE, DURATION_NS)
    background.extract_foreground(scan(5 * DURATION_NS, CHAIR), None)
    background.extract_foreground(scan(6 * DURATION_NS, CHAIR), None)
    return background


def kept():
    memory = BackgroundMemory()
    memory.keep(learned())
    return memory


def test_recalled_background_does_not_learn_again_in_a_new_stream():
    # The stream time of a new call starts below the time of the call that learned.
    background = kept().recall(PLACE, POSE)

    assert background.extract_foreground(scan(0, CHAIR, PERSON), None).points_mm == (PERSON,)


@pytest.mark.parametrize("place", [ParkedPlace("nuusku", "stop-2"), ParkedPlace("other", "stop-1")])
def test_other_place_or_robot_recalls_nothing(place):
    assert kept().recall(place, POSE) is None


@pytest.mark.parametrize(
    "pose",
    [
        LaserPose(1030, -1960, 179.9),
        LaserPose(1000, -2000, 180.4),
        LaserPose(1000, -2000, -179.7),
        LaserPose(1000, -2000, 179.9 + 720.0),
    ],
)
def test_pose_in_tolerance_recalls_the_background(pose):
    assert kept().recall(PLACE, pose) is not None


@pytest.mark.parametrize(
    "pose",
    [
        LaserPose(1051, -2000, 179.9),
        LaserPose(1040, -1960, 179.9),
        LaserPose(1000, -2000, -179.5),
        LaserPose(1000, -2000, 0.0),
    ],
)
def test_pose_out_of_tolerance_recalls_nothing(pose):
    assert kept().recall(PLACE, pose) is None


def test_extreme_headings_are_compared_without_an_error():
    background = PlaceBackground(PLACE, LaserPose(0, 0, -1.7e308), DURATION_NS)

    assert isinstance(background.is_at(LaserPose(0, 0, 1.7e308)), bool)


def test_memory_holds_one_background_for_each_robot():
    memory = kept()
    next_place = ParkedPlace("nuusku", "stop-2")
    memory.keep(learned(next_place))
    memory.keep(learned(ParkedPlace("other", "stop-1")))

    assert memory.recall(PLACE, POSE) is None
    assert memory.recall(next_place, POSE) is not None


def test_full_memory_drops_the_robot_that_was_kept_least_recently():
    """A client with no TLS selects the robot names, so they must not fill the memory."""
    places = [ParkedPlace(f"robot-{number}", "stop-1") for number in range(MAX_ROBOTS + 1)]
    memory = BackgroundMemory()
    for place in places[:MAX_ROBOTS]:
        memory.keep(learned(place))

    memory.keep(learned(places[0]))
    memory.keep(learned(places[MAX_ROBOTS]))

    recalled = [memory.recall(place, POSE) is not None for place in places]
    assert recalled == [True, False] + [True] * (MAX_ROBOTS - 1)


def test_last_person_is_kept_for_each_robot():
    memory = BackgroundMemory()
    memory.remember_person("nuusku", PERSON)
    memory.remember_person("nuusku", CHAIR)

    assert memory.last_person_mm("nuusku") == CHAIR
    assert memory.last_person_mm("other") is None


def test_full_memory_drops_the_person_that_was_seen_least_recently():
    robots = [f"robot-{number}" for number in range(MAX_ROBOTS + 1)]
    memory = BackgroundMemory()
    for robot_id in robots[:MAX_ROBOTS]:
        memory.remember_person(robot_id, PERSON)

    memory.remember_person(robots[0], PERSON)
    memory.remember_person(robots[MAX_ROBOTS], PERSON)

    remembered = [memory.last_person_mm(robot_id) is not None for robot_id in robots]
    assert remembered == [True, False] + [True] * (MAX_ROBOTS - 1)


@pytest.mark.parametrize("fields", [("", "stop-1"), ("nuusku", "")])
def test_place_needs_both_names(fields):
    with pytest.raises(ValueError, match="empty"):
        ParkedPlace(*fields)
