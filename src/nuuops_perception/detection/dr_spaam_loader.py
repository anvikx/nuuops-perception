"""Loads the tested DR-SPAAM weights, and no other file."""

import hashlib
import io
import pickle
from pathlib import Path

import torch

from nuuops_perception.detection.dr_spaam_network import DrSpaamNetwork

# File ckpt_jrdb_ann_ft_dr_spaam_e20.pth, the weights that the tests of this project used.
WEIGHTS_SHA256 = "861ca286ab68c0ab227529435fa62f11a89ce4b20e53cbbdb788c1c545a85dd9"
_MODEL_KEY = "model_state"


class DrSpaamLoader:
    """Reads the weights file once and builds the network from the bytes that it checked.

    The pickle in a checkpoint file can run code. The checksum is checked before any byte
    is parsed, and the same bytes are then loaded, so the file cannot change in between.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> DrSpaamNetwork:
        """Return the network in evaluation mode.

        Raises:
            ValueError: The file cannot be read, is not the file with the pinned checksum,
                or does not hold the weights of this network.
        """
        data = self._read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != WEIGHTS_SHA256:
            msg = f"{self._path} is not the tested weights file: its SHA-256 is {digest}"
            raise ValueError(msg)

        network = DrSpaamNetwork()
        try:
            network.load_state_dict(self._parse(data), strict=True)
        except RuntimeError as error:
            msg = f"{self._path} does not hold the weights of this network: {error}"
            raise ValueError(msg) from error
        return network.eval()

    def _read(self) -> bytes:
        try:
            return self._path.read_bytes()
        except OSError as error:
            msg = f"cannot read the weights file {self._path}: {error}"
            raise ValueError(msg) from error

    def _parse(self, data: bytes) -> dict[str, torch.Tensor]:
        try:
            checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, RuntimeError, EOFError) as error:
            msg = f"{self._path} is not a checkpoint file: {error}"
            raise ValueError(msg) from error

        state = self._find_state(checkpoint)
        if state is None:
            msg = f"{self._path} has no dict of weights under the key {_MODEL_KEY!r}"
            raise ValueError(msg)
        return state

    @staticmethod
    def _find_state(checkpoint: object) -> dict[str, torch.Tensor] | None:
        if not isinstance(checkpoint, dict):
            return None

        state = checkpoint.get(_MODEL_KEY)
        return state if isinstance(state, dict) else None
