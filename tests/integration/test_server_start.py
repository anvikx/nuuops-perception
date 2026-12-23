"""The server that the operator starts must serve the real core and must stop on a signal."""

import asyncio
import os
import socket
import subprocess
import sys

import grpc
import pytest
from grpc import aio
from test_mutual_tls import channel_credentials, make_identity

from nuuops_perception.rpc.main import serve
from nuuops_perception.rpc.perception_server import PerceptionServer
from nuuops_perception.rpc.robot_authorizer import RobotAuthorizer
from nuuops_perception.rpc.server_binding import ServerBinding
from nuuops_perception.rpc.server_settings import (
    CERTIFICATE_VARIABLE,
    CLIENT_CA_VARIABLE,
    CLIENT_ROBOTS_VARIABLE,
    PLAINTEXT_ROBOTS_VARIABLE,
    PORT_VARIABLE,
    PRIVATE_KEY_VARIABLE,
    read_authorizer,
    read_binding,
)
from nuuops_perception.wire.v1 import perception_pb2 as pb
from nuuops_perception.wire.v1 import perception_pb2_grpc as pb_grpc

ROBOT = "nuusku"
CLIENT_NAME = "nuuops-backend"
OTHER_CLIENT_NAME = "test-bench"
OTHER_ROBOT = "bench-robot"
SHORT_STOP_GRACE_S = 0.1
LOOPBACK = "127.0.0.1"
READY_TIMEOUT_S = 30
CALL_TIMEOUT_S = 10
EXIT_TIMEOUT_S = 30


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


def cancel_event():
    return pb.ClientEvent(request_id=2, cancel=pb.CancelTracking())


async def open_and_cancel(port):
    """Open a call, cancel it and return the statuses of the two replies."""
    async with aio.insecure_channel(f"{LOOPBACK}:{port}") as channel:
        await asyncio.wait_for(channel.channel_ready(), READY_TIMEOUT_S)
        rpc = pb_grpc.PerceptionStub(channel).Track(timeout=CALL_TIMEOUT_S)
        await rpc.write(acquire_event())
        opened = await rpc.read()
        await rpc.write(cancel_event())
        cancelled = await rpc.read()
        assert await rpc.code() is grpc.StatusCode.OK
        return opened.observation.status, cancelled.observation.status


def test_server_serves_the_real_core_until_it_is_told_to_stop():
    port = free_port()

    async def scenario():
        stop = asyncio.Event()
        binding = ServerBinding(LOOPBACK, port, tls=None)
        authorizer = RobotAuthorizer({}, frozenset({ROBOT}))
        serving = asyncio.create_task(serve(binding, authorizer, stop))

        statuses = await open_and_cancel(port)
        stop.set()
        await asyncio.wait_for(serving, EXIT_TIMEOUT_S)
        return statuses

    assert asyncio.run(scenario()) == (pb.TARGET_STATUS_ACQUIRING, pb.TARGET_STATUS_IDLE)
    # The port is free again, so the server released it.
    with socket.socket() as probe:
        probe.bind((LOOPBACK, port))


def test_started_program_serves_and_exits_cleanly_on_a_stop_signal():
    port = free_port()
    environment = os.environ | {PORT_VARIABLE: str(port), PLAINTEXT_ROBOTS_VARIABLE: ROBOT}
    command = [sys.executable, "-m", "nuuops_perception.rpc.main"]
    program = subprocess.Popen(command, env=environment)  # noqa: S603  # No outside argument.
    try:
        statuses = asyncio.run(open_and_cancel(port))
        program.terminate()

        assert program.wait(EXIT_TIMEOUT_S) == 0
    finally:
        program.kill()
        program.wait(EXIT_TIMEOUT_S)

    assert statuses == (pb.TARGET_STATUS_ACQUIRING, pb.TARGET_STATUS_IDLE)


def test_stop_ends_an_open_call_and_frees_the_port():
    """A stop must not wait for a client that keeps its call open."""
    port = free_port()

    async def scenario():
        binding = ServerBinding(LOOPBACK, port, tls=None)
        authorizer = RobotAuthorizer({}, frozenset({ROBOT}))
        server = PerceptionServer(binding, authorizer, SHORT_STOP_GRACE_S)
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
        first = PerceptionServer(ServerBinding(LOOPBACK, 0, tls=None), nobody)
        port = await first.start()
        second = PerceptionServer(ServerBinding(LOOPBACK, port, tls=None), nobody)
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
            ServerBinding(LOOPBACK, port, tls=None), RobotAuthorizer({}, frozenset())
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
        read_binding(environment), read_authorizer(environment), SHORT_STOP_GRACE_S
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
