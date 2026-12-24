"""One person must give one detection, and the port must keep what the original code keeps."""

import numpy as np
import pytest

from nuuops_perception.detection.person_suppressor import PersonSuppressor

MAX_DIFFERENCE = 1e-6


def test_matches_original(reference_data):
    reference = reference_data

    centres, scores = PersonSuppressor().suppress(
        reference["suppress_ranges"],
        reference["suppress_angles"],
        reference["suppress_scores"],
        reference["suppress_offsets"],
    )

    assert centres.shape == reference["suppress_centres"].shape
    assert np.abs(centres - reference["suppress_centres"]).max() < MAX_DIFFERENCE
    assert np.abs(scores - reference["suppress_kept_scores"]).max() < MAX_DIFFERENCE


def test_reference_has_many_and_few_detections(reference_data):
    reference = reference_data

    assert 1 < len(reference["suppress_kept_scores"]) < len(reference["suppress_scores"])


def test_keeps_best_person():
    ranges = np.array([4.0, 4.0])
    angles = np.array([0.0, 0.01])
    scores = np.array([0.6, 0.9])
    offsets = np.zeros((2, 2))

    centres, kept = PersonSuppressor().suppress(ranges, angles, scores, offsets)

    assert kept.tolist() == [0.9]
    assert centres.shape == (1, 2)
    assert centres[0] == pytest.approx([4.0 * np.cos(0.01), 4.0 * np.sin(0.01)])


def test_keeps_two_people_in_score_order():
    ranges = np.array([3.0, 3.0])
    angles = np.array([-0.5, 0.5])
    scores = np.array([0.3, 0.8])

    centres, kept = PersonSuppressor().suppress(ranges, angles, scores, np.zeros((2, 2)))

    assert kept.tolist() == [0.8, 0.3]
    assert centres[0, 1] > 0 > centres[1, 1]


def test_distance_limit_is_half_a_metre():
    ranges = np.array([4.0, 4.0, 4.0])
    # 0.49 m and 0.51 m left of the first beam on the same range, with no offset.
    angles = np.array([0.0, 0.49 / 4.0, 0.51 / 4.0])
    scores = np.array([0.9, 0.8, 0.7])

    _, kept = PersonSuppressor().suppress(ranges, angles, scores, np.zeros((3, 2)))

    assert kept.tolist() == [0.9, 0.7]


def test_offset_moves_the_centre():
    ranges = np.array([4.0])

    centres, _ = PersonSuppressor().suppress(
        ranges, np.array([0.0]), np.array([0.5]), np.array([[0.0, 0.3]])
    )

    # The offset is in the beam frame: y runs along the beam, x runs across it.
    assert centres[0] == pytest.approx([4.3, 0.0])


def test_no_beams_give_no_people():
    centres, kept = PersonSuppressor().suppress(
        np.empty(0), np.empty(0), np.empty(0), np.empty((0, 2))
    )

    assert centres.shape == (0, 2)
    assert kept.shape == (0,)


def test_refuses_different_lengths():
    with pytest.raises(ValueError, match="same number of beams"):
        PersonSuppressor().suppress(np.zeros(3), np.zeros(3), np.zeros(2), np.zeros((3, 2)))
