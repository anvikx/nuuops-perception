"""A link with no TLS must never be reachable from another host."""

from concurrent import futures
from pathlib import Path

import grpc
import pytest

from nuuops_perception.rpc.server_binding import ServerBinding
from nuuops_perception.rpc.tls_files import TlsFiles

ANY_FREE_PORT = 0
MAX_PORT = 65535


def tls_files(directory):
    return TlsFiles(directory / "server.cert", directory / "server.key", directory / "ca.cert")


@pytest.fixture
def server():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    yield server
    server.stop(grace=None)


@pytest.mark.parametrize("host", ["127.0.0.1", "127.8.9.10", "::1"])
def test_loopback_address_needs_no_tls(host):
    assert ServerBinding(host, ANY_FREE_PORT, tls=None).tls is None


@pytest.mark.parametrize(
    "host",
    [
        "0.0.0.0",  # noqa: S104
        "::",
        "10.8.0.5",
        "192.168.1.20",
        "169.254.1.1",
        "fe80::1",
        "::ffff:10.8.0.5",
        " 127.0.0.1",
        "localhost",
        "perception",
        "[::1]",
        "",
    ],
)
def test_other_host_with_no_tls_is_refused(host):
    # A name is refused also when it means loopback today: its lookup can change.
    with pytest.raises(ValueError, match="TLS files are required"):
        ServerBinding(host, ANY_FREE_PORT, tls=None)


@pytest.mark.parametrize("host", ["0.0.0.0", "perception"])  # noqa: S104
def test_other_host_with_tls_is_accepted(host, tmp_path):
    assert ServerBinding(host, ANY_FREE_PORT, tls_files(tmp_path)).host == host


def test_highest_port_is_accepted():
    assert ServerBinding("127.0.0.1", MAX_PORT, tls=None).port == MAX_PORT


@pytest.mark.parametrize("port", [-1, MAX_PORT + 1])
def test_port_out_of_range_is_refused(port):
    with pytest.raises(ValueError, match="port must be"):
        ServerBinding("127.0.0.1", port, tls=None)


@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_loopback_binding_opens_a_port(server, host):
    port = ServerBinding(host, ANY_FREE_PORT, tls=None).bind(server)

    assert 0 < port <= MAX_PORT


def test_missing_tls_file_stops_the_bind(server, tmp_path):
    # A server that cannot read its TLS files must not fall back to a link with no TLS.
    binding = ServerBinding("127.0.0.1", ANY_FREE_PORT, tls_files(Path(tmp_path)))

    with pytest.raises(OSError, match="server"):
        binding.bind(server)


@pytest.mark.parametrize("empty", ["server.cert", "server.key", "ca.cert"])
def test_empty_tls_file_stops_the_bind(server, tmp_path, empty):
    # With an empty file of trusted clients the server would start and then refuse each client.
    for name in ("server.cert", "server.key", "ca.cert"):
        (tmp_path / name).write_bytes(b"" if name == empty else b"not empty")
    binding = ServerBinding("127.0.0.1", ANY_FREE_PORT, tls_files(tmp_path))

    with pytest.raises(ValueError, match=f"{empty} is empty"):
        binding.bind(server)
