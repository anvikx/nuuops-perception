"""The network must give the scores of the original code, with the scan memory of the caller."""

import numpy as np
import pytest
import torch

from nuuops_perception.detection.beam_grid import BEAM_COUNT
from nuuops_perception.detection.scan_cutter import CUTOUT_POINTS

MAX_DIFFERENCE = 1e-4


def test_matches_original(reference_network, reference_data):
    memory = None
    for index in range(len(reference_data["cutouts"])):
        cutouts = torch.from_numpy(reference_data["cutouts"][index])

        score, offset, memory = reference_network(cutouts, memory)

        assert np.abs(score.numpy() - reference_data["scores"][index]).max() < MAX_DIFFERENCE
        assert np.abs(offset.numpy() - reference_data["offsets"][index]).max() < MAX_DIFFERENCE


def test_memory_changes_the_second_answer(reference_network, reference_data):
    first = torch.from_numpy(reference_data["cutouts"][0])
    second = torch.from_numpy(reference_data["cutouts"][1])
    _, _, memory = reference_network(first, None)

    with_memory, _, _ = reference_network(second, memory)
    without_memory, _, _ = reference_network(second, None)

    assert (with_memory - without_memory).abs().max() > MAX_DIFFERENCE


def test_two_sessions_do_not_share_memory(reference_network, reference_data):
    cutouts = [torch.from_numpy(c) for c in reference_data["cutouts"]]
    alone = None
    for cutout in cutouts:
        alone_score, _, alone = reference_network(cutout, alone)
    first, second = None, None

    for cutout, other in zip(cutouts, reversed(cutouts), strict=True):
        first_score, _, first = reference_network(cutout, first)
        _, _, second = reference_network(other, second)

    assert torch.equal(first_score, alone_score)


def test_returns_one_score_and_offset_for_each_beam(reference_network, reference_data):
    score, offset, memory = reference_network(torch.from_numpy(reference_data["cutouts"][0]), None)

    assert score.shape == (BEAM_COUNT,)
    assert offset.shape == (BEAM_COUNT, 2)
    assert memory.shape[0] == BEAM_COUNT
    assert score.min() > 0.0
    assert score.max() < 1.0
    assert not score.requires_grad


def test_refuses_cutouts_of_a_wrong_size(reference_network):
    with pytest.raises(ValueError, match="cutouts"):
        reference_network(torch.zeros(BEAM_COUNT, CUTOUT_POINTS + 1), None)


def test_refuses_memory_of_another_scan_size(reference_network, reference_data):
    cutouts = torch.from_numpy(reference_data["cutouts"][0])
    _, _, memory = reference_network(cutouts, None)

    with pytest.raises(ValueError, match="memory"):
        reference_network(cutouts[:100], memory)
