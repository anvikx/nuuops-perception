"""A detector must keep one scan memory for its own search and return only sure, near persons.

The tests with the reference network have random parameters, so they show how the memory is
used and not where a person is. Only the tests with the real weights find persons.
"""

import math

import pytest
import torch

from nuuops_perception.detection.dr_spaam_detector import DrSpaamDetector
from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.scan_frame import ScanFrame
from synthetic_room import (
    FORWARD_BEAM,
    MAX_PERSON_ERROR_MM,
    FixedNetwork,
    SureNetwork,
    make_frame,
    needs_weights,
    room_points_mm,
)

PERSON_MM = (2000.0, 0.0)
FAR_WALL_MM = 12_000.0
SCAN_COUNT = 6
SETTLING_SCANS = 5
TURNING_SCANS = 20
TURN_PER_SCAN_DEG = 3.3


def detect_all(detector, scans):
    return [detector.detect(make_frame(points, index)) for index, points in enumerate(scans)]


def walking_scans(start_x_mm):
    return [room_points_mm((start_x_mm + 40.0 * index, 0.0)) for index in range(4)]


@pytest.fixture(scope="module")
def sure_network(reference_network):
    return SureNetwork(reference_network)


@pytest.mark.parametrize(("score", "count"), [(0.89, 0), (0.9, 1), (0.91, 1)])
def test_only_sure_persons_are_returned(score, count):
    detector = DrSpaamDetector(FixedNetwork({FORWARD_BEAM: score}))

    people = detector.detect(make_frame(((2000, 0),)))

    assert len(people) == count


@pytest.mark.parametrize(("distance_mm", "count"), [(10_000, 1), (10_001, 0)])
def test_range_limit_is_from_the_laser(distance_mm, count):
    # The laser is not at the map origin, so a limit on the map position gives another result.
    detector = DrSpaamDetector(FixedNetwork({FORWARD_BEAM: 1.0}))
    frame = ScanFrame(1, 0, 0, ((5000 + distance_mm, 0),), LaserPose(5000, 0, 0.0))

    people = detector.detect(frame)

    assert len(people) == count


def test_missing_beam_is_no_person():
    # Every beam of an empty scan reads the missing range, so a sure network must not matter.
    detector = DrSpaamDetector(FixedNetwork({FORWARD_BEAM: 1.0}))

    assert detector.detect(make_frame(())) == ()


def test_position_is_in_map_millimetres():
    detector = DrSpaamDetector(FixedNetwork({FORWARD_BEAM: 1.0}))
    frame = ScanFrame(1, 0, 0, ((1000, 4000),), LaserPose(1000, 2000, 90.0))

    (person,) = detector.detect(frame)

    assert person.position_mm == pytest.approx((1000.0, 4000.0), abs=0.01)
    assert all(type(value) is float for value in person.position_mm)


def test_each_person_is_a_separate_object():
    detector = DrSpaamDetector(FixedNetwork({FORWARD_BEAM: 0.95, FORWARD_BEAM + 180: 1.0}))

    people = detector.detect(make_frame(((2000, 0), (0, 2000))))

    assert [person.position_mm for person in people] == [
        pytest.approx((0.0, 2000.0), abs=0.01),
        pytest.approx((2000.0, 0.0), abs=0.01),
    ]
    assert [person.score for person in people] == pytest.approx([1.0, 0.95])
    assert all(type(person.score) is float for person in people)


def test_a_better_prediction_out_of_range_hides_a_near_one():
    # Both predictions are the same person, and the better one says that it is too far away.
    detector = DrSpaamDetector(FixedNetwork({FORWARD_BEAM: 1.0, FORWARD_BEAM + 1: 0.95}))

    assert detector.detect(make_frame(((10_100, 0), (9_900, 86)))) == ()


class FailingNetwork:
    """Fail on the second scan and keep the memory that each scan came with."""

    def __init__(self):
        self.memories = []

    def __call__(self, cutouts, memory):
        self.memories.append(memory)
        if len(self.memories) == 2:
            msg = "the network failed"
            raise RuntimeError(msg)
        beam_count = cutouts.shape[0]
        return torch.zeros(beam_count), torch.zeros(beam_count, 2), torch.ones(1)


def test_failed_network_keeps_the_memory():
    network = FailingNetwork()
    detector = DrSpaamDetector(network)
    detector.detect(make_frame(()))

    with pytest.raises(RuntimeError):
        detector.detect(make_frame(()))
    detector.detect(make_frame(()))

    before_failure, after_failure = network.memories[1:]
    assert before_failure is not None
    assert after_failure is before_failure


class DetectionProbe:
    """Keep the diagnostic of the last detection."""

    def __init__(self):
        self.detection = None

    def record_detection(self, build):
        self.detection = build()


def test_diagnoses_found_and_missed_persons():
    probe = DetectionProbe()
    network = FixedNetwork({FORWARD_BEAM: 0.95, FORWARD_BEAM + 180: 0.8})
    detector = DrSpaamDetector(network, probe)

    people = detector.detect(make_frame(((2000, 0), (0, 2000))))

    assert probe.detection.candidates == people
    missed = probe.detection.rejected[0]
    assert missed.position_mm == pytest.approx((0.0, 2000.0), abs=0.01)
    assert missed.score == pytest.approx(0.8)


def test_rejected_diagnostics_are_the_best_few():
    probe = DetectionProbe()
    beams = range(0, 541, 60)
    network = FixedNetwork({beam: 0.1 + index / 20 for index, beam in enumerate(beams)})

    DrSpaamDetector(network, probe).detect(make_frame(room_points_mm()))

    scores = [missed.score for missed in probe.detection.rejected]
    assert scores == pytest.approx([0.55, 0.5, 0.45, 0.4, 0.35])


def test_diagnostics_do_not_change_the_detection(sure_network):
    scans = walking_scans(1500.0)

    with_diagnostics = detect_all(DrSpaamDetector(sure_network, DetectionProbe()), scans)

    assert with_diagnostics == detect_all(DrSpaamDetector(sure_network), scans)


def test_searches_are_separate(sure_network):
    near, far = walking_scans(1500.0), walking_scans(3000.0)
    near_alone = detect_all(DrSpaamDetector(sure_network), near)
    far_alone = detect_all(DrSpaamDetector(sure_network), far)
    near_detector = DrSpaamDetector(sure_network)
    far_detector = DrSpaamDetector(sure_network)

    mixed = [
        (near_detector.detect(make_frame(a, index)), far_detector.detect(make_frame(b, index)))
        for index, (a, b) in enumerate(zip(near, far, strict=True))
    ]

    assert [first for first, _ in mixed] == near_alone
    assert [second for _, second in mixed] == far_alone
    # The memory changes the result, or a shared memory would pass this test too.
    assert near_alone[-1] != DrSpaamDetector(sure_network).detect(make_frame(near[-1], 3))


def test_empty_scan_updates_memory(sure_network):
    first, last = walking_scans(1500.0)[:2]

    with_empty = detect_all(DrSpaamDetector(sure_network), [first, (), last])
    without_empty = detect_all(DrSpaamDetector(sure_network), [first, last])

    assert with_empty[-1] != without_empty[-1]


@needs_weights
def test_finds_standing_person(real_network):
    scans = [room_points_mm(PERSON_MM)] * SCAN_COUNT

    for people in detect_all(DrSpaamDetector(real_network), scans):
        assert len(people) == 1
        assert math.dist(people[0].position_mm, PERSON_MM) < MAX_PERSON_ERROR_MM


@needs_weights
def test_empty_scan(real_network):
    assert detect_all(DrSpaamDetector(real_network), [()] * SCAN_COUNT) == [()] * SCAN_COUNT


@needs_weights
def test_far_points_only(real_network):
    scans = [room_points_mm((FAR_WALL_MM - 500.0, 0.0), wall_mm=FAR_WALL_MM)] * SCAN_COUNT

    assert detect_all(DrSpaamDetector(real_network), scans) == [()] * SCAN_COUNT


@needs_weights
def test_whole_degree_heading(real_network):
    detector = DrSpaamDetector(real_network)

    for sequence in range(TURNING_SCANS):
        heading_deg = -30.0 + TURN_PER_SCAN_DEG * sequence
        points = room_points_mm(PERSON_MM, heading_deg=heading_deg)
        people = detector.detect(make_frame(points, sequence, float(round(heading_deg))))

        if sequence >= SETTLING_SCANS:
            assert any(
                math.dist(person.position_mm, PERSON_MM) < MAX_PERSON_ERROR_MM for person in people
            ), f"scan {sequence} at {heading_deg} degrees"
