"""Keeps one detection for each person from the predictions of all beams.

Ported from the DR-SPAAM repository RWTHVision/2D_lidar_person_detection, commit d12e902,
GPL-3.0 (function nms_predicted_center in dr_spaam/utils/utils.py). Changes made on
2026-12-24: a class with a fixed distance, input checks, and only the kept centres and scores
are returned (no instance mask and no previous frame).
"""

import numpy as np
from numpy.typing import NDArray

MIN_DISTANCE_M = 0.5


class PersonSuppressor:
    """Drops each prediction that lies within MIN_DISTANCE_M of a better one."""

    def suppress(
        self,
        ranges: NDArray[np.float64],
        angles: NDArray[np.float64],
        scores: NDArray[np.float64],
        offsets: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the kept centres in metres in the laser frame, and their scores.

        The offset of a beam is in the frame of that beam: x across the beam, y along it.
        The result is sorted by score, best first. Inputs are read as float64.

        Raises:
            ValueError: The inputs do not have the same number of beams.
        """
        ranges = np.asarray(ranges, dtype=np.float64)
        angles = np.asarray(angles, dtype=np.float64)
        scores = np.asarray(scores, dtype=np.float64)
        offsets = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)
        counts = {len(ranges), len(angles), len(scores), len(offsets)}
        if len(counts) != 1:
            msg = "ranges, angles, scores and offsets need the same number of beams"
            raise ValueError(msg)

        centres = self._centres(ranges, angles, offsets)
        # The original reverses an ascending sort, so a tie keeps the later beam first.
        order = np.argsort(scores)[::-1]
        centres = centres[order]
        scores = scores[order]

        kept = self._kept_mask(centres)
        return centres[kept], scores[kept]

    @staticmethod
    def _kept_mask(centres: NDArray[np.float64]) -> NDArray[np.bool_]:
        differences = centres[:, None, :] - centres[None, :, :]
        distances = np.hypot(differences[..., 0], differences[..., 1])
        kept = np.ones(len(centres), dtype=np.bool_)
        for i in range(len(centres)):
            if not kept[i]:
                continue

            kept[distances[i] < MIN_DISTANCE_M] = False
            kept[i] = True
        return kept

    @staticmethod
    def _centres(
        ranges: NDArray[np.float64],
        angles: NDArray[np.float64],
        offsets: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        along = ranges + offsets[:, 1]
        across_angle = np.arctan2(offsets[:, 0], along)
        distance = along / np.cos(across_angle)
        angle = angles + across_angle
        return np.stack((distance * np.cos(angle), distance * np.sin(angle)), axis=1)
