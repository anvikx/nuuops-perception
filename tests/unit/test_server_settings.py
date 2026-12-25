"""A setting that cannot be used must stop the start, and no setting must allow nobody."""

from pathlib import Path

import pytest

from nuuops_perception.rpc.call_refused_error import CallRefusedError
from nuuops_perception.rpc.robot_authorizer import COMMON_NAME_KEY, TRANSPORT_KEY
from nuuops_perception.rpc.server_binding import ServerBinding
from nuuops_perception.rpc.server_settings import (
    CERTIFICATE_VARIABLE,
    CLIENT_CA_VARIABLE,
    CLIENT_ROBOTS_VARIABLE,
    DEFAULT_HOST,
    DEFAULT_PORT,
    HOST_VARIABLE,
    MAP_VARIABLE,
    PLAINTEXT_ROBOTS_VARIABLE,
    PORT_VARIABLE,
    PRIVATE_KEY_VARIABLE,
    WEIGHTS_VARIABLE,
    read_authorizer,
    read_binding,
    read_map_path,
    read_weights_path,
)
from nuuops_perception.rpc.tls_files import TlsFiles

PLAINTEXT_PEER = {TRANSPORT_KEY: [b"insecure"]}
TLS_SETTINGS = {
    CERTIFICATE_VARIABLE: "/run/tls/server.cert",
    PRIVATE_KEY_VARIABLE: "/run/tls/server.secret",
    CLIENT_CA_VARIABLE: "/run/tls/clients.cert",
}


def tls_peer(name):
    return {TRANSPORT_KEY: [b"ssl"], COMMON_NAME_KEY: [name.encode()]}


def is_allowed(authorizer, peer, robot_id):
    try:
        authorizer.authorize(peer, robot_id)
    except CallRefusedError:
        return False
    return True


def test_no_setting_gives_a_loopback_server_with_no_tls():
    assert read_binding({}) == ServerBinding(DEFAULT_HOST, DEFAULT_PORT, tls=None)


def test_empty_settings_count_as_not_set():
    environment = {HOST_VARIABLE: "", PORT_VARIABLE: " ", CERTIFICATE_VARIABLE: ""}

    assert read_binding(environment) == ServerBinding(DEFAULT_HOST, DEFAULT_PORT, tls=None)


def test_tls_files_allow_an_address_that_other_hosts_reach():
    environment = TLS_SETTINGS | {HOST_VARIABLE: "0.0.0.0", PORT_VARIABLE: "7443"}  # noqa: S104

    binding = read_binding(environment)

    files = TlsFiles(
        Path("/run/tls/server.cert"), Path("/run/tls/server.secret"), Path("/run/tls/clients.cert")
    )
    assert binding == ServerBinding("0.0.0.0", 7443, files)  # noqa: S104


def test_address_that_other_hosts_reach_needs_the_tls_files():
    with pytest.raises(ValueError, match="TLS files are required"):
        read_binding({HOST_VARIABLE: "0.0.0.0"})  # noqa: S104


@pytest.mark.parametrize("missing", sorted(TLS_SETTINGS))
def test_a_part_of_the_tls_files_is_refused(missing):
    """With a part of the files, a server with no client check must not start."""
    environment = {name: file for name, file in TLS_SETTINGS.items() if name != missing}

    with pytest.raises(ValueError, match="or none of them"):
        read_binding(environment)


@pytest.mark.parametrize("port", ["grpc", "-1", "70000", "50051.0", "\uff11\uff12"])
def test_port_that_is_not_a_port_number_is_refused(port):
    with pytest.raises(ValueError, match="port"):
        read_binding({PORT_VARIABLE: port})


def test_no_setting_allows_no_robot():
    authorizer = read_authorizer({})

    assert not is_allowed(authorizer, PLAINTEXT_PEER, "nuusku")
    assert not is_allowed(authorizer, tls_peer("nuuops-backend"), "nuusku")


def test_each_client_gets_only_the_robots_of_its_entry():
    environment = {
        CLIENT_ROBOTS_VARIABLE: " nuuops-backend = nuusku, second ; bench=bench-robot;",
        PLAINTEXT_ROBOTS_VARIABLE: "local-robot",
    }

    authorizer = read_authorizer(environment)

    assert is_allowed(authorizer, tls_peer("nuuops-backend"), "nuusku")
    assert is_allowed(authorizer, tls_peer("nuuops-backend"), "second")
    assert is_allowed(authorizer, tls_peer("bench"), "bench-robot")
    assert not is_allowed(authorizer, tls_peer("bench"), "nuusku")
    assert not is_allowed(authorizer, tls_peer("nuuops-backend"), "local-robot")
    assert is_allowed(authorizer, PLAINTEXT_PEER, "local-robot")
    assert not is_allowed(authorizer, PLAINTEXT_PEER, "nuusku")


@pytest.mark.parametrize("entry", ["nuuops-backend", "=nuusku", "nuuops-backend=", "a=b;c"])
def test_client_entry_with_no_name_or_no_robot_is_refused(entry):
    with pytest.raises(ValueError, match="client=robot"):
        read_authorizer({CLIENT_ROBOTS_VARIABLE: entry})


def test_entry_with_the_wrong_separator_between_clients_is_refused():
    """A comma between two clients would make the second entry a robot of the first."""
    with pytest.raises(ValueError, match="client=robot"):
        read_authorizer({CLIENT_ROBOTS_VARIABLE: "bench=a,other=b"})


def test_client_with_two_entries_is_refused():
    """The operator must see the conflict. The server must not select one of the entries."""
    with pytest.raises(ValueError, match="twice"):
        read_authorizer({CLIENT_ROBOTS_VARIABLE: "bench=a;bench=b"})


@pytest.mark.parametrize("environment", [{}, {WEIGHTS_VARIABLE: ""}, {WEIGHTS_VARIABLE: "  "}])
def test_missing_weights_setting_names_the_variable(environment):
    with pytest.raises(ValueError, match=WEIGHTS_VARIABLE):
        read_weights_path(environment)


def test_missing_weights_file_names_the_file(tmp_path):
    file = tmp_path / "absent.pth"

    with pytest.raises(ValueError, match=r"absent\.pth"):
        read_weights_path({WEIGHTS_VARIABLE: str(file)})


def test_weights_directory_is_not_a_file(tmp_path):
    with pytest.raises(ValueError, match=tmp_path.name):
        read_weights_path({WEIGHTS_VARIABLE: str(tmp_path)})


def test_existing_weights_file_gives_its_path(tmp_path):
    file = tmp_path / "weights.pth"
    file.write_bytes(b"x")

    assert read_weights_path({WEIGHTS_VARIABLE: f" {file} "}) == file


@pytest.mark.parametrize("environment", [{}, {MAP_VARIABLE: ""}, {MAP_VARIABLE: "  "}])
def test_no_map_setting_gives_no_map(environment):
    assert read_map_path(environment) is None


def test_map_setting_that_names_no_file_stops_the_start(tmp_path):
    """The operator asked for the filter, so the server must not run without it."""
    for path in (tmp_path / "missing.map", tmp_path):
        with pytest.raises(ValueError, match=f"{MAP_VARIABLE} names {path}"):
            read_map_path({MAP_VARIABLE: str(path)})


def test_existing_map_file_gives_its_path(tmp_path):
    file = tmp_path / "room.map"
    file.touch()

    assert read_map_path({MAP_VARIABLE: f" {file} "}) == file
