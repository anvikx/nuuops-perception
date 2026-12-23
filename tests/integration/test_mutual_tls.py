"""Only a client with a trusted certificate can reach the server, and its name selects the robot.

openssl makes the certificates in a temporary directory. The test uses real TLS handshakes
on loopback, so it proves the gRPC settings and the auth context keys that the authorizer
reads. One server has no TLS, to prove what gRPC reports for such a link. The asyncio server
is asked too, because the authorizer refuses each auth context that it does not know.

Each certificate here is self-signed and the client certificate is also the client CA. That
is test material only: TlsFiles says why a deployment needs a CA for the clients.
"""

import asyncio
import shutil
import subprocess
from concurrent import futures

import grpc
import pytest
from grpc import aio

from nuuops_perception.rpc.call_refused_error import CallRefusedError
from nuuops_perception.rpc.robot_authorizer import RobotAuthorizer
from nuuops_perception.rpc.server_binding import ServerBinding
from nuuops_perception.rpc.tls_files import TlsFiles

ROBOT = "nuusku"
CLIENT_NAME = "nuuops-backend"
PROBE_METHOD = "/test.Probe/Peer"
OPENSSL_TIMEOUT_S = 60
CALL_TIMEOUT_S = 10
SERVER_STOP_S = 5


def make_identity(directory, name):
    """Write a self-signed certificate and its key. Return (certificate file, key file)."""
    openssl = shutil.which("openssl")
    assert openssl is not None, "the test needs the openssl command"
    certificate_file = directory / f"{name}.cert"
    key_file = directory / f"{name}.key"
    command = [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1"]
    command += ["-keyout", str(key_file), "-out", str(certificate_file)]
    command += ["-subj", f"/CN={name}", "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1"]

    completed = subprocess.run(  # noqa: S603  # No argument comes from outside this file.
        command, capture_output=True, text=True, check=False, timeout=OPENSSL_TIMEOUT_S
    )

    assert completed.returncode == 0, completed.stderr
    return certificate_file, key_file


def channel_credentials(server_certificate, identity=None):
    if identity is None:
        return grpc.ssl_channel_credentials(root_certificates=server_certificate.read_bytes())

    certificate_file, key_file = identity
    return grpc.ssl_channel_credentials(
        root_certificates=server_certificate.read_bytes(),
        private_key=key_file.read_bytes(),
        certificate_chain=certificate_file.read_bytes(),
    )


@pytest.fixture(scope="module")
def identities(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tls")
    return {name: make_identity(directory, name) for name in ("server", CLIENT_NAME, "stranger")}


def start_probe_server(authorizer, binding):
    """Start a server whose one method answers with the robot decision for its peer."""

    def answer(request, context):
        try:
            authorizer.authorize(context.auth_context(), request.decode())
        except CallRefusedError as refused:
            context.abort(refused.code, refused.detail)
        return b"allowed"

    handler = grpc.method_handlers_generic_handler(
        "test.Probe", {"Peer": grpc.unary_unary_rpc_method_handler(answer)}
    )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    server.add_generic_rpc_handlers((handler,))
    port = binding.bind(server)
    server.start()
    return server, port


@pytest.fixture(scope="module")
def tls_server(identities):
    server_certificate, server_key = identities["server"]
    client_certificate, _ = identities[CLIENT_NAME]
    binding = ServerBinding(
        "127.0.0.1", 0, TlsFiles(server_certificate, server_key, client_certificate)
    )
    authorizer = RobotAuthorizer({CLIENT_NAME: frozenset({ROBOT})}, frozenset())
    server, port = start_probe_server(authorizer, binding)
    yield port
    server.stop(grace=None).wait(SERVER_STOP_S)


@pytest.fixture(scope="module")
def plaintext_server():
    binding = ServerBinding("127.0.0.1", 0, tls=None)
    authorizer = RobotAuthorizer({CLIENT_NAME: frozenset({"tls-only"})}, frozenset({ROBOT}))
    server, port = start_probe_server(authorizer, binding)
    yield port
    server.stop(grace=None).wait(SERVER_STOP_S)


def ask(port, credentials, robot_id=ROBOT):
    with grpc.secure_channel(f"localhost:{port}", credentials) as channel:
        return channel.unary_unary(PROBE_METHOD)(robot_id.encode(), timeout=CALL_TIMEOUT_S)


def test_trusted_client_gets_its_robot(tls_server, identities):
    server_certificate, _ = identities["server"]

    reply = ask(tls_server, channel_credentials(server_certificate, identities[CLIENT_NAME]))

    assert reply == b"allowed"


def test_trusted_client_gets_no_other_robot(tls_server, identities):
    server_certificate, _ = identities["server"]
    credentials = channel_credentials(server_certificate, identities[CLIENT_NAME])

    with pytest.raises(grpc.RpcError) as raised:
        ask(tls_server, credentials, robot_id="other")

    assert raised.value.code() is grpc.StatusCode.PERMISSION_DENIED


@pytest.mark.parametrize("client", [None, "stranger"], ids=["no certificate", "not trusted"])
def test_client_with_no_trusted_certificate_cannot_connect(tls_server, identities, client):
    server_certificate, _ = identities["server"]
    identity = None if client is None else identities[client]

    with pytest.raises(grpc.RpcError) as raised:
        ask(tls_server, channel_credentials(server_certificate, identity))

    assert raised.value.code() is grpc.StatusCode.UNAVAILABLE


def test_client_with_no_tls_cannot_connect(tls_server):
    with (
        grpc.insecure_channel(f"localhost:{tls_server}") as channel,
        pytest.raises(grpc.RpcError) as raised,
    ):
        channel.unary_unary(PROBE_METHOD)(ROBOT.encode(), timeout=CALL_TIMEOUT_S)

    assert raised.value.code() is grpc.StatusCode.UNAVAILABLE


@pytest.mark.parametrize(
    ("robot_id", "code"),
    [(ROBOT, None), ("tls-only", grpc.StatusCode.PERMISSION_DENIED)],
    ids=["plaintext robot", "robot of a TLS client"],
)
def test_peer_with_no_tls_gets_only_the_plaintext_robots(plaintext_server, robot_id, code):
    with grpc.insecure_channel(f"127.0.0.1:{plaintext_server}") as channel:
        call = channel.unary_unary(PROBE_METHOD)
        if code is None:
            assert call(robot_id.encode(), timeout=CALL_TIMEOUT_S) == b"allowed"
            return

        with pytest.raises(grpc.RpcError) as raised:
            call(robot_id.encode(), timeout=CALL_TIMEOUT_S)

    assert raised.value.code() is code


async def ask_async_server(authorizer, binding, open_channel):
    """Start an asyncio server, ask it once for the robot decision, and stop it."""

    async def answer(request, context):
        try:
            authorizer.authorize(context.auth_context(), request.decode())
        except CallRefusedError as refused:
            await context.abort(refused.code, refused.detail)
        return b"allowed"

    handler = grpc.method_handlers_generic_handler(
        "test.Probe", {"Peer": grpc.unary_unary_rpc_method_handler(answer)}
    )
    server = aio.server()
    server.add_generic_rpc_handlers((handler,))
    port = binding.bind(server)
    await server.start()
    try:
        async with open_channel(port) as channel:
            return await channel.unary_unary(PROBE_METHOD)(ROBOT.encode(), timeout=CALL_TIMEOUT_S)
    finally:
        await server.stop(grace=None)


def test_asyncio_server_knows_a_peer_with_no_tls():
    binding = ServerBinding("127.0.0.1", 0, tls=None)
    authorizer = RobotAuthorizer({}, frozenset({ROBOT}))

    def open_channel(port):
        return aio.insecure_channel(f"127.0.0.1:{port}")

    assert asyncio.run(ask_async_server(authorizer, binding, open_channel)) == b"allowed"


def test_asyncio_server_knows_a_trusted_client(identities):
    server_certificate, server_key = identities["server"]
    client_certificate, _ = identities[CLIENT_NAME]
    binding = ServerBinding(
        "127.0.0.1", 0, TlsFiles(server_certificate, server_key, client_certificate)
    )
    authorizer = RobotAuthorizer({CLIENT_NAME: frozenset({ROBOT})}, frozenset())
    credentials = channel_credentials(server_certificate, identities[CLIENT_NAME])

    def open_channel(port):
        return aio.secure_channel(f"localhost:{port}", credentials)

    assert asyncio.run(ask_async_server(authorizer, binding, open_channel)) == b"allowed"
