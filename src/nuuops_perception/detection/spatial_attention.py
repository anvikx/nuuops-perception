"""Lets the features of a cutout look at the memory of its neighbours in the last scan.

Ported from the DR-SPAAM repository RWTHVision/2D_lidar_person_detection, commit d12e902,
GPL-3.0 (class _SpatialAttentionMemory in dr_spaam/model/dr_spaam.py). Changes made on
2026-12-24: the caller owns the memory, so the module holds no state between calls; one scan
with no batch axis; inference only; the masked softmax uses a boolean mask.
"""

import torch
from torch import nn

LEAKY_SLOPE = 0.1


class SpatialAttention(nn.Module):
    """Mixes the new features with the memory of the beams that are near.

    The name of the layer conv is the name in the checkpoint file. The strict load of the
    weights needs it.
    """

    def __init__(
        self,
        channels: int,
        points: int,
        embedding_length: int,
        memory_rate: float,
        window_size: int,
    ) -> None:
        super().__init__()
        self._memory_rate = memory_rate
        self._half_window = window_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(channels, embedding_length, kernel_size=points),
            nn.BatchNorm1d(embedding_length),
            nn.LeakyReLU(negative_slope=LEAKY_SLOPE),
        )

    def forward(self, features: torch.Tensor, memory: torch.Tensor | None) -> torch.Tensor:
        """Return the new memory. With no memory, the features are the memory."""
        if memory is None:
            return features

        similarity = self._embed(features) @ self._embed(memory).T
        weights = similarity.masked_fill(~self._neighbours(features.shape[0]), -torch.inf)
        weights = weights.softmax(dim=-1)

        beams, channels, points = memory.shape
        attended = (weights @ memory.reshape(beams, channels * points)).reshape(memory.shape)
        return self._memory_rate * features + (1.0 - self._memory_rate) * attended

    def _embed(self, features: torch.Tensor) -> torch.Tensor:
        embedding: torch.Tensor = self.conv(features).squeeze(-1)
        return embedding

    def _neighbours(self, beams: int) -> torch.Tensor:
        indices = torch.arange(beams)
        distance = (indices.unsqueeze(1) - indices.unsqueeze(0)).abs()
        return distance <= self._half_window
