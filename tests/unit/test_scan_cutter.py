"""The cutouts must be the ones the network was trained on, or the scores mean nothing."""

import numpy as np
import pytest
import torch

from nuuops_perception.detection.beam_grid import BEAM_COUNT
from nuuops_perception.detection.scan_cutter import CUTOUT_POINTS, ScanCutter

MAX_DIFFERENCE = 1e-4


CLOSE_SCAN_INDEXES = range(5, 10)


def test_matches_original(reference_data):
    angles = torch.from_numpy(reference_data["beam_angles"])

    for ranges, expected in zip(reference_data["ranges"], reference_data["cutouts"], strict=True):
        cutouts = ScanCutter().cut(torch.from_numpy(ranges), angles)

        assert cutouts.shape == (BEAM_COUNT, CUTOUT_POINTS)
        assert np.abs(cutouts.numpy() - expected).max() < MAX_DIFFERENCE


def test_cutout_is_centred_on_the_range_and_scaled_by_the_depth():
    angles = torch.from_numpy(
        np.linspace(-np.radians(135), np.radians(135), BEAM_COUNT, dtype=np.float32)
    )
    ranges = torch.full((BEAM_COUNT,), 5.0)

    cutouts = ScanCutter().cut(ranges, angles)

    assert torch.allclose(cutouts[270], torch.zeros(CUTOUT_POINTS), atol=1e-5)


def test_a_wall_behind_the_person_is_clamped_to_the_depth():
    angles = torch.from_numpy(
        np.linspace(-np.radians(135), np.radians(135), BEAM_COUNT, dtype=np.float32)
    )
    ranges = torch.full((BEAM_COUNT,), 5.0)
    ranges[271:] = 9.0

    cutouts = ScanCutter().cut(ranges, angles)

    assert cutouts[270].max() == pytest.approx(1.0)
    assert cutouts[270].min() >= -1.0


def test_refuses_ranges_and_angles_of_different_length():
    with pytest.raises(ValueError, match="same number of beams"):
        ScanCutter().cut(torch.zeros(10), torch.zeros(9))


def test_reference_has_close_scans(reference_data):
    # A window with more beams than the cutout has points takes the area average path.
    # Only a range under about 2 m gives one.
    for index in CLOSE_SCAN_INDEXES:
        assert reference_data["ranges"][index].min() < 2.0


@pytest.mark.parametrize("bad_range", [np.nan, np.inf, -np.inf])
def test_refuses_a_range_that_is_not_finite(bad_range):
    angles = torch.from_numpy(np.linspace(-2.0, 2.0, BEAM_COUNT, dtype=np.float32))
    ranges = torch.full((BEAM_COUNT,), 5.0)
    ranges[100] = bad_range

    with pytest.raises(ValueError, match="finite"):
        ScanCutter().cut(ranges, angles)


@pytest.mark.parametrize("beams", [0, 1])
def test_refuses_fewer_than_two_beams(beams):
    with pytest.raises(ValueError, match="at least 2 beams"):
        ScanCutter().cut(torch.ones(beams), torch.zeros(beams))
