"""The grid must give the beam of each point, or the detector reads the wrong place."""

import numpy as np
import pytest

from nuuops_perception.detection.beam_grid import (
    BEAM_COUNT,
    BEAM_STEP_DEG,
    FIRST_BEAM_DEG,
    BeamGrid,
)
from nuuops_perception.detection.scan_cutter import MISSING_RANGE_M
from nuuops_perception.model.laser_pose import LaserPose

POSE = LaserPose(x_mm=1200, y_mm=-3400, heading_deg=37)
ROUNDING_TOLERANCE_MM = 2.0
MIN_KEPT_BEAMS = 500


def beams_to_points(pose, beam_indices, ranges_m, true_heading_deg):
    angles = np.radians(
        true_heading_deg + FIRST_BEAM_DEG + BEAM_STEP_DEG * np.asarray(beam_indices)
    )
    ranges_mm = np.asarray(ranges_m) * 1000.0
    x = pose.x_mm + ranges_mm * np.cos(angles)
    y = pose.y_mm + ranges_mm * np.sin(angles)
    return np.rint(np.stack((x, y), axis=1)).astype(np.int64)


def test_grid_round_trip():
    beams = np.arange(0, BEAM_COUNT, 7)
    ranges = np.linspace(1.0, 10.0, len(beams))
    points = beams_to_points(POSE, beams, ranges, 37)

    grid = BeamGrid(POSE, points)
    result = grid.ranges_m()

    assert result.shape == (BEAM_COUNT,)
    assert result.dtype == np.float32
    assert np.all(np.abs(result[beams] - ranges) * 1000 <= ROUNDING_TOLERANCE_MM)
    assert np.count_nonzero(result != MISSING_RANGE_M) == len(beams)


def test_grid_phase():
    beams = np.arange(0, BEAM_COUNT, 5)
    ranges = np.full(len(beams), 6.0)
    points = beams_to_points(POSE, beams, ranges, 37.2)

    grid = BeamGrid(POSE, points)

    assert grid.phase_deg == pytest.approx(0.2, abs=0.01)
    assert np.count_nonzero(grid.ranges_m() != MISSING_RANGE_M) == len(beams)
    assert np.all(np.abs(grid.ranges_m()[beams] - 6.0) * 1000 <= ROUNDING_TOLERANCE_MM)


def test_missing_beams():
    points = beams_to_points(POSE, [10, 300], [2.0, 4.0], 37)

    result = BeamGrid(POSE, points).ranges_m()

    assert result[10] == pytest.approx(2.0, abs=0.002)
    assert result[300] == pytest.approx(4.0, abs=0.002)
    others = np.delete(result, [10, 300])
    assert np.all(others == np.float32(MISSING_RANGE_M))


def test_empty_scan_has_phase_zero():
    for points in (np.empty((0, 2), dtype=np.int64), [], np.asarray([])):
        grid = BeamGrid(POSE, points)

        assert grid.phase_deg == 0.0
        assert np.all(grid.ranges_m() == np.float32(MISSING_RANGE_M))


def test_points_outside_the_field_of_view_and_at_the_laser_are_ignored():
    on_grid = beams_to_points(POSE, np.arange(0, BEAM_COUNT, 3), np.full(181, 5.0), 37)
    behind = beams_to_points(POSE, [-100], [5.0], 37)
    at_laser = np.array([[POSE.x_mm, POSE.y_mm]])
    points = np.concatenate((on_grid, behind, at_laser))

    result = BeamGrid(POSE, points).ranges_m()

    assert np.count_nonzero(result != np.float32(MISSING_RANGE_M)) == len(on_grid)


def test_nearer_point_wins_on_one_beam():
    points = beams_to_points(POSE, [50, 50], [8.0, 3.0], 37)

    result = BeamGrid(POSE, points).ranges_m()

    assert result[50] == pytest.approx(3.0, abs=0.002)


def test_to_map_mm_returns_the_beam_points():
    beams = np.array([0, 100, 270, 400, 540])
    ranges = np.array([1.5, 4.0, 7.0, 3.0, 9.5])
    points = beams_to_points(POSE, beams, ranges, 37)
    grid = BeamGrid(POSE, points)

    angles = grid.angles_rad()[beams]
    laser_xy = np.stack((ranges * np.cos(angles), ranges * np.sin(angles)), axis=1)

    assert np.abs(grid.to_map_mm(laser_xy) - points).max() <= ROUNDING_TOLERANCE_MM


def test_to_map_mm_follows_the_phase():
    beams = np.arange(0, BEAM_COUNT, 5)
    points = beams_to_points(POSE, beams, np.full(len(beams), 6.0), 37.2)
    grid = BeamGrid(POSE, points)
    angles = grid.angles_rad()[beams]
    laser_xy = np.stack((6.0 * np.cos(angles), 6.0 * np.sin(angles)), axis=1)

    assert np.abs(grid.to_map_mm(laser_xy) - points).max() <= ROUNDING_TOLERANCE_MM


def test_angles_cover_the_field_of_view():
    angles = np.degrees(BeamGrid(POSE, []).angles_rad())

    assert angles[0] == pytest.approx(-135.0)
    assert angles[-1] == pytest.approx(135.0)
    assert angles[270] == pytest.approx(0.0)


@pytest.mark.parametrize("shape", [(2, 3), (3, 1), (4,), (2, 2, 2), (0, 3), (1, 0), (0, 0)])
def test_refuses_points_that_are_not_pairs(shape):
    with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
        BeamGrid(POSE, np.zeros(shape, dtype=np.int64))


@pytest.mark.parametrize("position_error_mm", [8, 100])
def test_a_position_error_of_the_laser_keeps_the_beams(position_error_mm):
    # The scene is a square room seen from the true laser position. The pose is wrong on both
    # axes, so no point is on its beam centre. Each point must still go to its nearest beam.
    angles = np.radians(FIRST_BEAM_DEG + BEAM_STEP_DEG * np.arange(BEAM_COUNT))
    wall_mm = 5500.0
    reach_mm = wall_mm / np.maximum(np.abs(np.cos(angles)), np.abs(np.sin(angles)))
    points = np.rint(np.stack((reach_mm * np.cos(angles), reach_mm * np.sin(angles)), axis=1))
    pose = LaserPose(x_mm=position_error_mm, y_mm=position_error_mm, heading_deg=0)

    ranges = BeamGrid(pose, points.astype(np.int64)).ranges_m()

    assert np.count_nonzero(ranges != np.float32(MISSING_RANGE_M)) >= MIN_KEPT_BEAMS
