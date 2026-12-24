"""Cuts a small window of the scan around each beam, the input of the network.

Ported from the DR-SPAAM repository RWTHVision/2D_lidar_person_detection, commit d12e902,
GPL-3.0 (function scans_to_cutout in dr_spaam/utils/utils.py, the NumPy version that the
original detector calls). Changes made on 2026-12-24: PyTorch tensors, one scan with a fixed
centre, a class with fixed values, no stride and no unused options, and a check of the input.
"""

import math

import numpy as np
import torch

# Values of the DR-SPAAM model trained on JRDB. The original defaults are other values.
WINDOW_WIDTH_M = 1.0
WINDOW_DEPTH_M = 0.5
CUTOUT_POINTS = 56
# The network reads this range for a beam with no point.
MISSING_RANGE_M = 29.99

# A beam that reads a range near zero would give a window of almost half a turn.
_MIN_WINDOW_RANGE_M = 1e-2
_FULL_TURN_RAD = 2.0 * math.pi
_MIN_BEAMS = 2


class ScanCutter:
    """Gives each beam a window of the width of a person, scaled to the depth of a person.

    A cutout value of 0 is the range of its beam. The value is the distance to the beam
    range as a part of WINDOW_DEPTH_M, clamped to -1 and 1.
    """

    def cut(self, ranges: torch.Tensor, beam_angles: torch.Tensor) -> torch.Tensor:
        """Return the cutouts, one row for each beam, as an array of (beams, CUTOUT_POINTS).

        Raises:
            ValueError: The ranges and the angles are not two arrays of the same length, with
                at least 2 beams, or a range is not a finite number.
        """
        self._check(ranges, beam_angles)
        ranges = ranges.to(torch.float32)
        beam_angles = beam_angles.to(torch.float32)
        half_window = self._half_window(ranges)

        indices = self._beam_indices(beam_angles, half_window, CUTOUT_POINTS)
        values = self._interpolate(ranges, indices)
        crowded = (indices[-1] - indices[0]) > CUTOUT_POINTS
        if crowded.any():
            # A near person covers more beams than the cutout has points. Average them,
            # or the cutout skips beams.
            averaged = self._average_beams(ranges, beam_angles, half_window, indices, crowded)
            values[:, crowded] = averaged[:, crowded].to(values.dtype)

        outside = (indices < 0) | (indices > ranges.shape[0] - 1)
        values[outside] = MISSING_RANGE_M
        near = ranges - WINDOW_DEPTH_M
        far = ranges + WINDOW_DEPTH_M
        values = torch.where(values < near, near, values)
        values = torch.where(values > far, far, values)
        centred = (values - ranges) / WINDOW_DEPTH_M
        return centred.T.to(torch.float32).contiguous()

    @staticmethod
    def _check(ranges: torch.Tensor, beam_angles: torch.Tensor) -> None:
        if ranges.ndim != 1 or ranges.shape != beam_angles.shape:
            msg = "ranges and beam_angles need to be 1D arrays with the same number of beams"
            raise ValueError(msg)

        if ranges.shape[0] < _MIN_BEAMS:
            msg = f"a scan needs at least {_MIN_BEAMS} beams to give the angle between beams"
            raise ValueError(msg)

        if not torch.isfinite(ranges).all():
            msg = "every range needs to be a finite number"
            raise ValueError(msg)

    @staticmethod
    def _half_window(ranges: torch.Tensor) -> torch.Tensor:
        """Return the half angle of the window of each beam.

        This uses NumPy arctan in float32, as the original does. torch.atan differs from it by
        1 ulp for some values, and that moves an index across a tie of the area average, which
        then reads another beam.
        """
        reach = np.float32(0.5 * WINDOW_WIDTH_M) / np.maximum(
            ranges.numpy(), np.float32(_MIN_WINDOW_RANGE_M)
        )
        return torch.from_numpy(np.arctan(reach))

    @staticmethod
    def _beam_indices(
        beam_angles: torch.Tensor, half_window: torch.Tensor, points: int
    ) -> torch.Tensor:
        """Return the beam index of each window point, as a float between beams.

        The step between window points is float32 and the sum with the beam angle is float64,
        as in the original. A step in float64 moves an index across a tie of the area
        average, which then reads another beam.
        """
        step = 2.0 * half_window / (points - 1)
        offsets = torch.arange(points, dtype=torch.float64).unsqueeze(1) * step
        angles = (beam_angles - half_window).to(torch.float64) + offsets
        wrapped = (angles + math.pi) % _FULL_TURN_RAD - math.pi
        first = beam_angles[0].to(torch.float64)
        spacing = (beam_angles[1] - beam_angles[0]).to(torch.float64)
        return (wrapped - first) / spacing

    @staticmethod
    def _interpolate(ranges: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        last = ranges.shape[0] - 1
        low = indices.floor().long().clamp(min=0, max=last)
        high = (low + 1).clamp(max=last)
        ratio = (indices - low).clamp(min=0.0, max=1.0)
        return ranges[low] + ratio * (ranges[high] - ranges[low])

    def _average_beams(
        self,
        ranges: torch.Tensor,
        beam_angles: torch.Tensor,
        half_window: torch.Tensor,
        indices: torch.Tensor,
        crowded: torch.Tensor,
    ) -> torch.Tensor:
        beams_per_point = math.ceil(
            float(((indices[-1] - indices[0])[crowded]).max()) / CUTOUT_POINTS
        )
        dense = self._beam_indices(beam_angles, half_window, beams_per_point * CUTOUT_POINTS)
        nearest = dense.round().long().clamp(min=0, max=ranges.shape[0] - 1)
        grouped = ranges[nearest].reshape(CUTOUT_POINTS, beams_per_point, -1)
        return grouped.mean(dim=1)
