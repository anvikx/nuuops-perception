"""Shared test doubles."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from nuuops_perception.detection.dr_spaam_loader import DrSpaamLoader
from nuuops_perception.detection.dr_spaam_network import DrSpaamNetwork
from nuuops_perception.model.search_state import SearchState
from nuuops_perception.model.target_observation import TargetObservation
from nuuops_perception.model.target_status import TargetStatus
from nuuops_perception.rpc.server_settings import WEIGHTS_VARIABLE


class ScriptedSession:
    """Stands in for the perception core: a test sets its answers and reads what it was asked.

    Set on_scan to a function of the frame that returns the next observation, or that
    raises or blocks as a detector can.
    """

    def __init__(self):
        self.observation = TargetObservation(TargetStatus.ACQUIRING)
        self.on_scan = None
        self.acquired = []
        self.watched = []
        self.frames = []
        self.ages_ns = []
        self.waits_ns = []
        self.confirmed = []
        self.interrupted = []
        self.detection_ns = 0

    def acquire(self, stream_id, zone):
        self.acquired.append((stream_id, zone))
        return self.observation

    def watch(self, stream_id, zone, place):
        self.watched.append((stream_id, zone, place))
        self.observation = TargetObservation(
            TargetStatus.ACQUIRING, search_state=SearchState.LEARNING
        )
        return self.observation

    def observe(self, frame, *, age_ns=0, waited_ns=0):
        self.frames.append(frame)
        self.ages_ns.append(age_ns)
        self.waits_ns.append(waited_ns)
        if self.on_scan is not None:
            self.observation = self.on_scan(frame)
        return self.observation

    def confirm(self, candidate_id):
        self.confirmed.append(candidate_id)
        pending = self.observation
        if (
            pending.status is TargetStatus.AWAITING_CONFIRMATION
            and pending.candidate_id == candidate_id
        ):
            self.observation = replace(
                pending, status=TargetStatus.LOCKED, velocity_mm_s=(0.0, 0.0)
            )
        return self.observation

    def current(self):
        return self.observation

    def cancel(self):
        self.observation = TargetObservation(TargetStatus.IDLE)
        return self.observation

    def interrupt(self, stream_id):
        self.interrupted.append(stream_id)
        self.observation = TargetObservation(TargetStatus.LOST)
        return self.observation


@pytest.fixture
def session():
    return ScriptedSession()


# The formula that gave the parameters of tests/fixtures/dr_spaam/reference.npz. A seeded
# generator is applied to the sorted parameter names, so the fixture holds nothing from the
# real weights. The output layers have a gain because the random features vary little.
REFERENCE_SEED = 20261224
REFERENCE_HEAD_GAIN = 30.0
REFERENCE_HEAD_PREFIXES = ("conv_cls.", "conv_reg.")
REFERENCE_PATH = Path(__file__).parent / "fixtures" / "dr_spaam" / "reference.npz"


def reference_parameters(shapes):
    generator = np.random.default_rng(REFERENCE_SEED)
    parameters = {}
    for name in sorted(shapes):
        shape = tuple(shapes[name])
        if name.endswith("num_batches_tracked"):
            parameters[name] = torch.zeros(shape, dtype=torch.int64)
            continue

        noise = generator.standard_normal(shape)
        if name.endswith("running_var"):
            value = 1.0 + 0.1 * np.abs(noise)
        elif name.endswith(("running_mean", "bias")):
            value = 0.1 * noise
        elif len(shape) == 1:
            value = 1.0 + 0.1 * noise
        else:
            value = noise * np.sqrt(1.0 / (shape[1] * shape[2]))
            if name.startswith(REFERENCE_HEAD_PREFIXES):
                value = value * REFERENCE_HEAD_GAIN
        parameters[name] = torch.from_numpy(value.astype(np.float32))
    return parameters


@pytest.fixture(scope="session")
def reference_data():
    # Plain arrays, not the lazy file object: its attribute proxy makes isinstance fail for the
    # garbage collector scan in test_stone_soup_tracker.
    with np.load(REFERENCE_PATH) as data:
        return {name: data[name] for name in data.files}


@pytest.fixture(scope="session")
def reference_network():
    network = DrSpaamNetwork()
    shapes = {name: tensor.shape for name, tensor in network.state_dict().items()}
    network.load_state_dict(reference_parameters(shapes), strict=True)
    return network.eval()


@pytest.fixture(scope="session")
def real_network():
    """Return the network with the tested weights, for a test that has needs_weights."""
    return DrSpaamLoader(Path(os.environ[WEIGHTS_VARIABLE])).load()
