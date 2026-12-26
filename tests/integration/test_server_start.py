"""The server that the operator starts must serve the real core and must stop on a signal."""

import asyncio
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import grpc
import numpy as np
import pytest
from grpc import aio
from test_mutual_tls import channel_credentials, make_identity

from nuuops_perception.rpc.main import _INFERENCE_THREADS, serve
from nuuops_perception.rpc.perception_server import PerceptionServer
from nuuops_perception.rpc.robot_authorizer import RobotAuthorizer
from nuuops_perception.rpc.server_binding import ServerBinding
from nuuops_perception.rpc.server_settings import (
    CERTIFICATE_VARIABLE,
    CLIENT_CA_VARIABLE,
    CLIENT_ROBOTS_VARIABLE,
    MAP_VARIABLE,
    PLAINTEXT_ROBOTS_VARIABLE,
    PORT_VARIABLE,
    PRIVATE_KEY_VARIABLE,
    WEIGHTS_VARIABLE,
    read_authorizer,
    read_binding,
)
from nuuops_perception.wire.v1 import perception_pb2 as pb
from nuuops_perception.wire.v1 import perception_pb2_grpc as pb_grpc
from synthetic_room import FORWARD_BEAM, FixedNetwork, needs_weights

ROBOT = "nuusku"
CLIENT_NAME = "nuuops-backend"
OTHER_CLIENT_NAME = "test-bench"
OTHER_ROBOT = "bench-robot"
SHORT_STOP_GRACE_S = 0.1
LOOPBACK = "127.0.0.1"
READY_TIMEOUT_S = 30
CALL_TIMEOUT_S = 10
EXIT_TIMEOUT_S = 30
PROGRAM = [sys.executable, "-m", "nuuops_perception.rpc.main"]
PROGRAM_WITHOUT_WEIGHTS = [
    sys.executable,
    str(Path(__file__).parents[1] / "server_without_weights.py"),
]
NO_PEOPLE = FixedNetwork({})
# The core learns the background for three seconds and only then uses the network. The gap is
# shorter than the stale timeout, so the last of these scans is the first one for the network.
SCAN_COUNT = 3
SCAN_GAP_NS = 1_500_000_000
TRACK_AND_CANCEL_STATUSES = [pb.TARGET_STATUS_ACQUIRING] * (1 + SCAN_COUNT) + [
    pb.TARGET_STATUS_IDLE
]


def free_port():
    """Return a port that was free a moment ago. The server needs its number before it starts."""
    with socket.socket() as probe:
        probe.bind((LOOPBACK, 0))
        return probe.getsockname()[1]


def assert_nothing_listens(port):
    """Fail if a socket still listens. A connection that the server closed can hold the port."""
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((LOOPBACK, port))


def acquire_event(robot_id=ROBOT):
    acquire = pb.AcquireTarget(
        center=pb.PositionMm(x_mm=1600.0, y_mm=0.0),
        radius_mm=400.0,
        robot_id=robot_id,
        stream_id=7,
        stale_timeout_ns=2_000_000_000,
        miss_tolerance_ns=0,
    )
    return pb.ClientEvent(request_id=1, acquire=acquire)


def scan_event(sequence):
    pose = pb.LaserPose(x_mm=0, y_mm=0, heading_deg=0.0)
    scan = pb.ScanFrame(
        sequence=sequence,
        elapsed_ns=sequence * SCAN_GAP_NS,
        age_at_send_ns=0,
        laser_pose=pose,
    )
    return pb.ClientEvent(request_id=2 + sequence, scan=scan)


def cancel_event():
    return pb.ClientEvent(request_id=2 + SCAN_COUNT, cancel=pb.CancelTracking())


async def track_and_cancel(port):
    """Acquire, send empty scans and cancel. Return the status of each reply."""
    async with aio.insecure_channel(f"{LOOPBACK}:{port}") as channel:
        await asyncio.wait_for(channel.channel_ready(), READY_TIMEOUT_S)
        rpc = pb_grpc.PerceptionStub(channel).Track(timeout=CALL_TIMEOUT_S)
        await rpc.write(acquire_event())
        replies = [await rpc.read()]
        for sequence in range(SCAN_COUNT):
            await rpc.write(scan_event(sequence))
            replies.append(await rpc.read())
        await rpc.write(cancel_event())
        replies.append(await rpc.read())
        assert await rpc.code() is grpc.StatusCode.OK
        return [reply.observation.status for reply in replies]


def test_server_serves_the_real_core_until_it_is_told_to_stop(caplog):
    port = free_port()

    async def scenario():
        stop = asyncio.Event()
        binding = ServerBinding(LOOPBACK, port, tls=None)
        authorizer = RobotAuthorizer({}, frozenset({ROBOT}))
        serving = asyncio.create_task(serve(NO_PEOPLE, binding, authorizer, stop))

        statuses = await track_and_cancel(port)
        stop.set()
        await asyncio.wait_for(serving, EXIT_TIMEOUT_S)
        return statuses

    with caplog.at_level("INFO"):
        assert asyncio.run(scenario()) == TRACK_AND_CANCEL_STATUSES
    assert f"listens on {LOOPBACK} port {port} without TLS" in caplog.text
    # The port is free again, so the server released it.
    with socket.socket() as probe:
        probe.bind((LOOPBACK, port))


def test_program_does_not_start_without_weights():
    port = free_port()
    environment = os.environ | {PORT_VARIABLE: str(port), WEIGHTS_VARIABLE: "", MAP_VARIABLE: ""}

    ended = subprocess.run(  # noqa: S603  # No outside argument.
        PROGRAM,
        env=environment,
        capture_output=True,
        text=True,
        timeout=EXIT_TIMEOUT_S,
        check=False,
    )

    assert ended.returncode != 0
    assert WEIGHTS_VARIABLE in ended.stderr
    assert re.match(r"\S+T\S+ INFO    main +the wall filter is off", ended.stderr)
    assert_nothing_listens(port)


@pytest.mark.parametrize("content", [None, "2D-Map-Ex4\nNumPoints: 2\nDATA\n0 0\n"])
def test_program_does_not_start_with_a_map_that_it_cannot_use(tmp_path, content):
    port = free_port()
    map_path = tmp_path / "room.map"
    if content is not None:
        map_path.write_text(content)
    weights_path = tmp_path / "weights.pth"
    weights_path.touch()
    settings = {
        PORT_VARIABLE: str(port),
        WEIGHTS_VARIABLE: str(weights_path),
        MAP_VARIABLE: str(map_path),
    }

    ended = subprocess.run(  # noqa: S603  # No outside argument.
        PROGRAM_WITHOUT_WEIGHTS,
        env=os.environ | settings,
        capture_output=True,
        text=True,
        timeout=EXIT_TIMEOUT_S,
        check=False,
    )

    assert ended.returncode != 0
    assert str(map_path) in ended.stderr
    assert_nothing_listens(port)


@pytest.mark.parametrize(
    ("map_points_mm", "last_status"),
    [
        (None, pb.TARGET_STATUS_AWAITING_CONFIRMATION),
        (np.array([[1600.0, 0.0]]), pb.TARGET_STATUS_ACQUIRING),
    ],
    ids=["no map", "map"],
)
def test_server_gives_its_map_to_the_tracking_call(map_points_mm, last_status):
    port = free_port()
    network = FixedNetwork({FORWARD_BEAM: 1.0})

    async def scenario():
        stop = asyncio.Event()
        binding = ServerBinding(LOOPBACK, port, tls=None)
        authorizer = RobotAuthorizer({}, frozenset({ROBOT}))
        serving = asyncio.create_task(
            serve(network, binding, authorizer, stop, map_points_mm=map_points_mm)
        )
        status = await see_one_point(port)
        stop.set()
        await asyncio.wait_for(serving, EXIT_TIMEOUT_S)
        return status

    assert asyncio.run(scenario()) == last_status


async def see_one_point(port):
    """Learn an empty scene, then send scans of one point. Return the last status."""
    async with aio.insecure_channel(f"{LOOPBACK}:{port}") as channel:
        await asyncio.wait_for(channel.channel_ready(), READY_TIMEOUT_S)
        rpc = pb_grpc.PerceptionStub(channel).Track(timeout=CALL_TIMEOUT_S)
        await rpc.write(acquire_event())
        await rpc.read()
        last_sequence = 2 * SCAN_COUNT
        for sequence in range(last_sequence + 1):
            event = scan_event(sequence)
            if sequence >= SCAN_COUNT:
                event.scan.points.add(x_mm=1600, y_mm=0)
            await rpc.write(event)
            reply = await rpc.read()
        await rpc.write(pb.ClientEvent(request_id=3 + last_sequence, cancel=pb.CancelTracking()))
        await rpc.read()
        return reply.observation.status


def run_until_stop_signal(program_command, settings):
    """Use the program as a client and stop it. Return the statuses, its output and its log."""
    port = free_port()
    environment = os.environ | {PORT_VARIABLE: str(port), PLAINTEXT_ROBOTS_VARIABLE: ROBOT}
    program = subprocess.Popen(  # noqa: S603  # No outside argument.
        program_command,
        env=environment | settings,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        statuses = asyncio.run(track_and_cancel(port))
        program.terminate()
        output, log = program.communicate(timeout=EXIT_TIMEOUT_S)

        assert program.returncode == 0
    finally:
        program.kill()
        program.communicate(timeout=EXIT_TIMEOUT_S)
    return statuses, output, log


@pytest.mark.parametrize("map_content", ["", "2D-Map-Ex4\nNumPoints: 1\nDATA\n0 0\n"])
def test_program_serves_with_its_thread_count_and_exits_on_a_stop_signal(tmp_path, map_content):
    weights_path = tmp_path / "weights.pth"
    weights_path.touch()
    map_path = tmp_path / "room.map"
    map_path.write_text(map_content)
    settings = {
        WEIGHTS_VARIABLE: str(weights_path),
        MAP_VARIABLE: str(map_path) if map_content else "",
    }

    statuses, output, log = run_until_stop_signal(PROGRAM_WITHOUT_WEIGHTS, settings)

    assert statuses == TRACK_AND_CANCEL_STATUSES
    assert output.split() == [str(_INFERENCE_THREADS)]
    assert f"the network is loaded from {weights_path}" in log


@needs_weights
def test_program_serves_with_the_real_weights():
    statuses, _, _ = run_until_stop_signal(PROGRAM, {})

    assert statuses == TRACK_AND_CANCEL_STATUSES


def test_stop_ends_an_open_call_and_frees_the_port():
    """A stop must not wait for a client that keeps its call open."""
    port = free_port()

    async def scenario():
        binding = ServerBinding(LOOPBACK, port, tls=None)
        authorizer = RobotAuthorizer({}, frozenset({ROBOT}))
        server = PerceptionServer(NO_PEOPLE, binding, authorizer, SHORT_STOP_GRACE_S)
        await server.start()
        async with aio.insecure_channel(f"{LOOPBACK}:{port}") as channel:
            rpc = pb_grpc.PerceptionStub(channel).Track(timeout=CALL_TIMEOUT_S)
            await rpc.write(acquire_event())
            await rpc.read()

            await asyncio.wait_for(server.stop(), EXIT_TIMEOUT_S)
            return await rpc.code()

    assert asyncio.run(scenario()) is not grpc.StatusCode.OK
    assert_nothing_listens(port)


def test_second_server_on_the_same_port_does_not_start():
    """Two servers on one port would each give the same robot a call."""

    async def scenario():
        nobody = RobotAuthorizer({}, frozenset())
        first = PerceptionServer(NO_PEOPLE, ServerBinding(LOOPBACK, 0, tls=None), nobody)
        port = await first.start()
        second = PerceptionServer(NO_PEOPLE, ServerBinding(LOOPBACK, port, tls=None), nobody)
        try:
            with pytest.raises(RuntimeError):
                await second.start()
        finally:
            await second.stop()
            await first.stop()

    asyncio.run(scenario())


def test_port_in_use_stops_the_start():
    async def scenario(port):
        server = PerceptionServer(
            NO_PEOPLE, ServerBinding(LOOPBACK, port, tls=None), RobotAuthorizer({}, frozenset())
        )
        await server.start()

    with socket.socket() as holder:
        holder.bind((LOOPBACK, 0))
        holder.listen()

        with pytest.raises(RuntimeError):
            asyncio.run(scenario(holder.getsockname()[1]))


@pytest.fixture(scope="module")
def tls_material(tmp_path_factory):
    """Make the server identity, two client identities and one CA file for the two clients."""
    directory = tmp_path_factory.mktemp("server-tls")
    names = ("server", CLIENT_NAME, OTHER_CLIENT_NAME)
    identities = {name: make_identity(directory, name) for name in names}
    client_ca_file = directory / "clients.cert"
    client_ca_file.write_bytes(
        identities[CLIENT_NAME][0].read_bytes() + identities[OTHER_CLIENT_NAME][0].read_bytes()
    )
    return identities, client_ca_file


async def open_tls_call(tls_material, client, robot_id):
    """Start a mutual TLS server from the settings. Return the first status or the refusal."""
    identities, client_ca_file = tls_material
    server_certificate, server_key = identities["server"]
    port = free_port()
    environment = {
        PORT_VARIABLE: str(port),
        CERTIFICATE_VARIABLE: str(server_certificate),
        PRIVATE_KEY_VARIABLE: str(server_key),
        CLIENT_CA_VARIABLE: str(client_ca_file),
        CLIENT_ROBOTS_VARIABLE: f"{CLIENT_NAME}={ROBOT};{OTHER_CLIENT_NAME}={OTHER_ROBOT}",
    }
    credentials = channel_credentials(
        server_certificate, None if client is None else identities[client]
    )
    server = PerceptionServer(
        NO_PEOPLE, read_binding(environment), read_authorizer(environment), SHORT_STOP_GRACE_S
    )
    await server.start()
    try:
        async with aio.secure_channel(f"localhost:{port}", credentials) as channel:
            rpc = pb_grpc.PerceptionStub(channel).Track(timeout=CALL_TIMEOUT_S)
            try:
                await rpc.write(acquire_event(robot_id))
                reply = await rpc.read()
            except aio.AioRpcError as refused:
                return refused.code()
            if reply is aio.EOF:
                return await rpc.code()
            rpc.cancel()
            return reply.observation.status
    finally:
        await server.stop()


@pytest.mark.parametrize(
    ("client", "robot_id", "outcome"),
    [
        (CLIENT_NAME, ROBOT, pb.TARGET_STATUS_ACQUIRING),
        (OTHER_CLIENT_NAME, OTHER_ROBOT, pb.TARGET_STATUS_ACQUIRING),
        (OTHER_CLIENT_NAME, ROBOT, grpc.StatusCode.PERMISSION_DENIED),
        (None, ROBOT, grpc.StatusCode.UNAVAILABLE),
    ],
    ids=["own robot", "second client", "robot of another client", "no certificate"],
)
def test_certificate_name_selects_the_robots_of_a_tracking_call(
    tls_material, client, robot_id, outcome
):
    """The settings, the TLS handshake and the authorizer must agree on the client name."""
    assert asyncio.run(open_tls_call(tls_material, client, robot_id)) == outcome
