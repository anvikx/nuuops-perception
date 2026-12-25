"""A square room with two-legged people, seen by a laser, and networks with chosen results."""

import math
import os

import numpy as np
import pytest
import torch

from nuuops_perception.detection.beam_grid import BEAM_COUNT, BEAM_STEP_DEG, FIRST_BEAM_DEG
from nuuops_perception.model.laser_pose import LaserPose
from nuuops_perception.model.scan_frame import ScanFrame
from nuuops_perception.rpc.server_settings import WEIGHTS_VARIABLE

needs_weights = pytest.mark.skipif(
    not os.environ.get(WEIGHTS_VARIABLE),
    reason=f"{WEIGHTS_VARIABLE} is not set, so the real weights file is not available",
)

SCAN_PERIOD_NS = 102_000_000
WALL_MM = 5500.0
LEG_RADIUS_MM = 55.0
LEG_OFFSET_MM = 120.0
# The direction from one leg to the other, for a person seen from the front and from the side.
LEGS_ACROSS = (0.0, 1.0)
LEGS_IN_LINE = (1.0, 0.0)
MAX_PERSON_ERROR_MM = 200.0
FORWARD_BEAM = 270


class FixedNetwork:
    """Gives chosen scores to beams, so a test can set what the network is sure of."""

    def __init__(self, scores):
        self._scores = scores

    def __call__(self, cutouts, memory):
        score = torch.zeros(cutouts.shape[0])
        for beam, value in self._scores.items():
            score[beam] = value
        return score, torch.zeros(cutouts.shape[0], 2), memory


class SureNetwork:
    """Moves the scores of a network above the limit and keeps their order.

    The reference network is never sure enough, so its results would all be empty.
    """

    def __init__(self, network):
        self._network = network

    def __call__(self, cutouts, memory):
        score, offset, new_memory = self._network(cutouts, memory)
        return 0.95 + 0.05 * score, offset, new_memory


class PlacedNetwork:
    """Reports each placed person exactly, so a test of the full flow needs no weights.

    The offset is relative to the range that the full scan shows. If that range is missing
    from the scan that the detector gets, the person lands beyond the range limit.
    """

    def __init__(self, *people_mm):
        self.people_mm = people_mm
        self.error = None

    def __call__(self, cutouts, memory):
        if self.error is not None:
            raise self.error

        score = torch.zeros(cutouts.shape[0])
        offset = torch.zeros(cutouts.shape[0], 2)
        legs = legs_mm(self.people_mm, LEGS_ACROSS)
        for x, y in self.people_mm:
            leg_direction = math.atan2(y - LEG_OFFSET_MM, x)
            beam = round((math.degrees(leg_direction) - FIRST_BEAM_DEG) / BEAM_STEP_DEG)
            angle = beam_angle_rad(beam)
            reach = min(leg_range_mm(angle, leg) for leg in legs)
            across = y * math.cos(angle) - x * math.sin(angle)
            along = x * math.cos(angle) + y * math.sin(angle)
            score[beam] = 1.0
            offset[beam] = torch.tensor([across, along - reach]) / 1000
        return score, offset, memory


class WallPersonNetwork(PlacedNetwork):
    """Reports the placed people, and also the wall point of one beam as a person."""

    def __init__(self, wall_beam):
        super().__init__()
        self._wall_beam = wall_beam

    def __call__(self, cutouts, memory):
        score, offset, new_memory = super().__call__(cutouts, memory)
        score[self._wall_beam] = 1.0
        offset[self._wall_beam] = 0.0
        return score, offset, new_memory


def beam_angle_rad(beam, heading_deg=0.0):
    return math.radians(heading_deg + FIRST_BEAM_DEG + BEAM_STEP_DEG * beam)


def legs_mm(people_mm, leg_axis):
    return [
        (x + side * leg_axis[0], y + side * leg_axis[1])
        for x, y in people_mm
        for side in (-LEG_OFFSET_MM, LEG_OFFSET_MM)
    ]


def leg_range_mm(angle_rad, leg_mm):
    along = leg_mm[0] * math.cos(angle_rad) + leg_mm[1] * math.sin(angle_rad)
    discriminant = along**2 - (math.hypot(*leg_mm) ** 2 - LEG_RADIUS_MM**2)
    if along <= 0 or discriminant < 0:
        return math.inf
    return along - math.sqrt(discriminant)


def room_points_mm(*people_mm, heading_deg=0.0, wall_mm=WALL_MM, leg_axis=LEGS_ACROSS):
    """Return the map points of a square room, seen from (0, 0) by a laser with this heading."""
    legs = legs_mm(people_mm, leg_axis)
    points = []
    for beam in range(BEAM_COUNT):
        angle = beam_angle_rad(beam, heading_deg)
        wall = wall_mm / max(abs(math.cos(angle)), abs(math.sin(angle)))
        reach = min([wall, *(leg_range_mm(angle, leg) for leg in legs)])
        points.append((round(reach * math.cos(angle)), round(reach * math.sin(angle))))
    return tuple(points)


def room_map_mm(wall_mm, spacing_mm=20):
    """Return the static map points of the square room, with no people."""
    along = np.arange(-wall_mm, wall_mm + 1, spacing_mm, dtype=np.float64)
    walls = [(np.full_like(along, side), along) for side in (-wall_mm, wall_mm)]
    return np.concatenate(
        [np.column_stack(pair) for x, y in walls for pair in ((x, y), (y, x))],
    )


def make_frame(points_mm, sequence=0, heading_deg=0.0):
    return ScanFrame(
        stream_id=1,
        sequence=sequence,
        elapsed_ns=sequence * SCAN_PERIOD_NS,
        points_mm=points_mm,
        laser_pose=LaserPose(0, 0, heading_deg),
    )
