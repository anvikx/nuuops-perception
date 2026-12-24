"""The tested weights must still find a person when the laser position is a few mm wrong."""

import math

import numpy as np
import pytest
import torch

from nuuops_perception.detection.beam_grid import BeamGrid
from nuuops_perception.detection.person_suppressor import PersonSuppressor
from nuuops_perception.detection.scan_cutter import ScanCutter
from nuuops_perception.model.laser_pose import LaserPose
from synthetic_room import MAX_PERSON_ERROR_MM, needs_weights, room_points_mm

PERSON_SCORE = 0.9
SCAN_COUNT = 6


def room_with_person_mm(person_x_mm):
    return np.array(room_points_mm((person_x_mm, 0.0)), dtype=np.int64)


def found_person(network, person_x_mm, pose_error_mm):
    points = room_with_person_mm(person_x_mm)
    grid = BeamGrid(LaserPose(x_mm=pose_error_mm, y_mm=pose_error_mm, heading_deg=0), points)
    ranges = grid.ranges_m()
    angles = grid.angles_rad()
    memory = None
    for _ in range(SCAN_COUNT):
        cutouts = ScanCutter().cut(torch.from_numpy(ranges), torch.from_numpy(angles))
        score, offset, memory = network(cutouts, memory)

    centres, kept_scores = PersonSuppressor().suppress(
        ranges, angles, score.numpy(), offset.numpy()
    )
    people = grid.to_map_mm(centres[kept_scores >= PERSON_SCORE])
    return any(math.dist(person, (person_x_mm, 0.0)) < MAX_PERSON_ERROR_MM for person in people)


@needs_weights
@pytest.mark.parametrize("pose_error_mm", [0, 8, 100])
def test_a_person_at_2_m_is_found_with_a_position_error(real_network, pose_error_mm):
    assert found_person(real_network, 2000, pose_error_mm)


@needs_weights
def test_a_close_scan_gives_finite_scores(real_network):
    points = room_with_person_mm(1000)
    grid = BeamGrid(LaserPose(x_mm=0, y_mm=0, heading_deg=0), points)

    score, offset, _ = real_network(
        ScanCutter().cut(torch.from_numpy(grid.ranges_m()), torch.from_numpy(grid.angles_rad())),
        None,
    )

    assert torch.isfinite(score).all()
    assert torch.isfinite(offset).all()
