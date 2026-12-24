"""The DR-SPAAM network: a score and an offset to the person centre for each beam.

Ported from the DR-SPAAM repository RWTHVision/2D_lidar_person_detection, commit d12e902,
GPL-3.0 (class DrSpaam in dr_spaam/model/dr_spaam.py and _common.py). Changes made on
2026-12-24: inference only (no dropout, no loss, no box output), one scan with no batch axis,
and the caller owns the scan memory, so one network can serve several sessions.
"""

from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional

from nuuops_perception.detection.scan_cutter import CUTOUT_POINTS
from nuuops_perception.detection.spatial_attention import LEAKY_SLOPE, SpatialAttention

# Values of the DR-SPAAM model trained on JRDB. The original defaults are other values.
EMBEDDING_LENGTH = 128
MEMORY_RATE = 0.5
WINDOW_SIZE = 17

_POOL_KERNEL = 2
# The two pools before the attention shorten the cutout by this factor.
_ATTENTION_POOL_FACTOR = _POOL_KERNEL**2
# Channel widths of the four convolution blocks. They are fixed by the checkpoint file. The last
# width of block 2 is the width of the scan memory, and the last of block 4 feeds the two heads.
_BLOCK_1_WIDTHS = (1, 64, 64, 128)
_BLOCK_2_WIDTHS = (128, 128, 128, 256)
_BLOCK_3_WIDTHS = (256, 256, 256, 512)
_BLOCK_4_WIDTHS = (512, 256, 128)
_MEMORY_CHANNELS = _BLOCK_2_WIDTHS[-1]
_HEAD_INPUT_CHANNELS = _BLOCK_4_WIDTHS[-1]
_OFFSET_DIMENSIONS = 2
_CUTOUT_AXES = 2


def _conv_bn_relu(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(inputs, outputs, kernel_size=3, padding=1),
        nn.BatchNorm1d(outputs),
        nn.LeakyReLU(negative_slope=LEAKY_SLOPE),
    )


def _conv_stack(*widths: int) -> nn.Sequential:
    return nn.Sequential(*(_conv_bn_relu(a, b) for a, b in pairwise(widths)))


class DrSpaamNetwork(nn.Module):
    """Scores each cutout of a scan with the memory of the scans before it.

    The attribute names conv_block_1 to conv_block_4, conv_cls, conv_reg and gate are the
    names in the checkpoint file. The strict load of the weights needs them.
    """

    def __init__(self) -> None:
        super().__init__()
        self._memory_points = CUTOUT_POINTS // _ATTENTION_POOL_FACTOR
        self.conv_block_1 = _conv_stack(*_BLOCK_1_WIDTHS)
        self.conv_block_2 = _conv_stack(*_BLOCK_2_WIDTHS)
        self.conv_block_3 = _conv_stack(*_BLOCK_3_WIDTHS)
        self.conv_block_4 = _conv_stack(*_BLOCK_4_WIDTHS)
        self.conv_cls = nn.Conv1d(_HEAD_INPUT_CHANNELS, 1, kernel_size=1)
        self.conv_reg = nn.Conv1d(_HEAD_INPUT_CHANNELS, _OFFSET_DIMENSIONS, kernel_size=1)
        self.gate = SpatialAttention(
            channels=_MEMORY_CHANNELS,
            points=self._memory_points,
            embedding_length=EMBEDDING_LENGTH,
            memory_rate=MEMORY_RATE,
            window_size=WINDOW_SIZE,
        )

    def forward(
        self, cutouts: torch.Tensor, memory: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the score, the offset and the new memory of a scan.

        The caller keeps the memory for the next scan of the same sensor. The offset is in
        the frame of the beam: x across the beam, y along it.

        Raises:
            ValueError: The cutouts or the memory have the wrong shape.
        """
        beams = self._check_cutouts(cutouts)
        self._check_memory(memory, beams)

        with torch.no_grad():
            features = self._pool(self.conv_block_1(cutouts.unsqueeze(1)))
            features = self._pool(self.conv_block_2(features))
            new_memory = self.gate(features, memory)

            summary = self.conv_block_4(self._pool(self.conv_block_3(new_memory)))
            summary = summary.mean(dim=-1, keepdim=True)
            score = torch.sigmoid(self.conv_cls(summary)).reshape(beams)
            offset = self.conv_reg(summary).reshape(beams, _OFFSET_DIMENSIONS)
        return score, offset, new_memory

    @staticmethod
    def _pool(features: torch.Tensor) -> torch.Tensor:
        return functional.max_pool1d(features, kernel_size=_POOL_KERNEL)

    def _check_cutouts(self, cutouts: torch.Tensor) -> int:
        if cutouts.ndim != _CUTOUT_AXES or cutouts.shape[1] != CUTOUT_POINTS:
            msg = f"cutouts must have the shape (beams, {CUTOUT_POINTS})"
            raise ValueError(msg)
        return cutouts.shape[0]

    def _check_memory(self, memory: torch.Tensor | None, beams: int) -> None:
        if memory is None:
            return

        expected = (beams, _MEMORY_CHANNELS, self._memory_points)
        if tuple(memory.shape) != expected:
            msg = f"memory must have the shape {expected}, got {tuple(memory.shape)}"
            raise ValueError(msg)
