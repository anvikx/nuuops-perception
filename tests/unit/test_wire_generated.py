"""The committed wire code must match the schema, or a peer gets a stale contract."""

import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "proto/nuuops_perception/wire/v1/perception.proto"
GENERATED_DIR = Path("nuuops_perception/wire/v1")
GENERATED_FILES = (
    "perception_pb2.py",
    "perception_pb2.pyi",
    "perception_pb2_grpc.py",
    "perception_pb2_grpc.pyi",
)
OUTPUT_FLAGS = ("--python_out", "--grpc_python_out", "--mypy_out", "--mypy_grpc_out")
PROTOC_TIMEOUT_S = 60
REGENERATE_COMMAND = (
    "uv run python -m grpc_tools.protoc -I proto "
    + " ".join(f"{flag}=src" for flag in OUTPUT_FLAGS)
    + f" {SCHEMA}"
)


@pytest.fixture(scope="module")
def regenerated_dir(tmp_path_factory):
    output = tmp_path_factory.mktemp("protoc")
    command = [sys.executable, "-m", "grpc_tools.protoc", "-I", "proto"]
    command += [f"{flag}={output}" for flag in OUTPUT_FLAGS]
    command.append(SCHEMA)

    completed = subprocess.run(  # noqa: S603  # No argument comes from outside this file.
        command,
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=PROTOC_TIMEOUT_S,
    )

    assert completed.returncode == 0, completed.stderr
    return output / GENERATED_DIR


@pytest.mark.parametrize("name", GENERATED_FILES)
def test_generated_file_matches_schema(regenerated_dir, name):
    committed = REPOSITORY_ROOT / "src" / GENERATED_DIR / name

    assert (regenerated_dir / name).read_bytes() == committed.read_bytes(), (
        f"{name} does not match the schema. Run: {REGENERATE_COMMAND}"
    )
