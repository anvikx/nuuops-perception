"""The memory update must mix the new features and the memory with the rate that was set."""

import pytest
import torch

from nuuops_perception.detection.spatial_attention import SpatialAttention

BEAMS = 6
CHANNELS = 4
POINTS = 3


def make_attention(memory_rate, window_size=1):
    attention = SpatialAttention(
        channels=CHANNELS,
        points=POINTS,
        embedding_length=5,
        memory_rate=memory_rate,
        window_size=window_size,
    )
    return attention.eval()


def test_the_features_are_the_memory_when_there_is_none():
    features = torch.randn(BEAMS, CHANNELS, POINTS)

    assert torch.equal(make_attention(0.25)(features, None), features)


@pytest.mark.parametrize("memory_rate", [0.25, 0.8])
def test_the_rate_is_the_share_of_the_new_features(memory_rate):
    # A window of one beam lets each beam look at its own memory only, so the result is the
    # plain mix and a swap of the rate with its complement is visible.
    features = torch.randn(BEAMS, CHANNELS, POINTS)
    memory = torch.randn(BEAMS, CHANNELS, POINTS)

    updated = make_attention(memory_rate)(features, memory)

    expected = memory_rate * features + (1.0 - memory_rate) * memory
    assert torch.allclose(updated, expected, atol=1e-6)
