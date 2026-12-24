"""The loader must refuse any file but the tested weights, before it parses a byte of it."""

import hashlib
import os
from pathlib import Path

import pytest
import torch

from nuuops_perception.detection import dr_spaam_loader
from nuuops_perception.detection.dr_spaam_loader import WEIGHTS_SHA256, DrSpaamLoader
from nuuops_perception.rpc.server_settings import WEIGHTS_VARIABLE
from synthetic_room import needs_weights

MODEL_KEY = "model_state"


def write_checkpoint(directory, state, key=MODEL_KEY):
    path = directory / "checkpoint.pth"
    torch.save({key: state}, path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_refuses_changed_weights_before_parsing(tmp_path, monkeypatch):
    path = tmp_path / "changed.pth"
    path.write_bytes(b"not the tested weights")

    def fail(*_args, **_kwargs):
        pytest.fail("the bytes were parsed")

    monkeypatch.setattr(dr_spaam_loader.torch, "load", fail)

    with pytest.raises(ValueError, match=r"changed\.pth"):
        DrSpaamLoader(path).load()


def test_loads_the_pinned_file_in_evaluation_mode(tmp_path, reference_network, monkeypatch):
    path, digest = write_checkpoint(tmp_path, reference_network.state_dict())

    monkeypatch.setattr(dr_spaam_loader, "WEIGHTS_SHA256", digest)

    network = DrSpaamLoader(path).load()

    assert not network.training
    for name, value in reference_network.state_dict().items():
        assert torch.equal(network.state_dict()[name], value)


def test_refuses_a_checkpoint_that_holds_python_objects(tmp_path, monkeypatch):
    # A pickle can run code when it loads, so only plain weights are allowed.
    path, digest = write_checkpoint(tmp_path, {"weight": Path("not a tensor")})
    monkeypatch.setattr(dr_spaam_loader, "WEIGHTS_SHA256", digest)

    with pytest.raises(ValueError, match="is not a checkpoint file"):
        DrSpaamLoader(path).load()


def test_refuses_a_file_without_the_model_state(tmp_path, reference_network, monkeypatch):
    path, digest = write_checkpoint(tmp_path, reference_network.state_dict(), key="other")
    monkeypatch.setattr(dr_spaam_loader, "WEIGHTS_SHA256", digest)

    with pytest.raises(ValueError, match=r"checkpoint\.pth"):
        DrSpaamLoader(path).load()


def test_refuses_a_state_that_does_not_fit_the_network(tmp_path, monkeypatch):
    path, digest = write_checkpoint(tmp_path, {"conv_cls.weight": torch.zeros(1)})
    monkeypatch.setattr(dr_spaam_loader, "WEIGHTS_SHA256", digest)

    with pytest.raises(ValueError, match=r"checkpoint\.pth"):
        DrSpaamLoader(path).load()


@pytest.mark.parametrize("state", [[1, 2, 3], "weights", 7])
def test_refuses_a_model_state_that_is_not_a_dict(tmp_path, monkeypatch, state):
    path, digest = write_checkpoint(tmp_path, state)
    monkeypatch.setattr(dr_spaam_loader, "WEIGHTS_SHA256", digest)

    with pytest.raises(ValueError, match=r"checkpoint\.pth.*dict"):
        DrSpaamLoader(path).load()


def test_refuses_a_missing_file(tmp_path):
    with pytest.raises(ValueError, match=r"absent\.pth"):
        DrSpaamLoader(tmp_path / "absent.pth").load()


@needs_weights
def test_real_weights_load():
    path = Path(os.environ[WEIGHTS_VARIABLE])

    network = DrSpaamLoader(path).load()

    assert not network.training
    assert hashlib.sha256(path.read_bytes()).hexdigest() == WEIGHTS_SHA256


@needs_weights
def test_real_weights_with_one_changed_byte_are_refused(tmp_path):
    data = bytearray(Path(os.environ[WEIGHTS_VARIABLE]).read_bytes())
    data[len(data) // 2] ^= 1
    changed = tmp_path / "changed_real.pth"
    changed.write_bytes(bytes(data))

    with pytest.raises(ValueError, match=r"changed_real\.pth"):
        DrSpaamLoader(changed).load()


@needs_weights
def test_real_weights_score_a_scan(reference_data):
    network = DrSpaamLoader(Path(os.environ[WEIGHTS_VARIABLE])).load()
    cutouts = torch.from_numpy(reference_data["cutouts"][0])

    score, offset, _ = network(cutouts, None)

    assert score.shape == (cutouts.shape[0],)
    assert torch.isfinite(score).all()
    assert torch.isfinite(offset).all()
