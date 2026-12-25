"""Server settings that the operator gives in the environment.

A value that cannot be used stops the start. A default would hide a typing error, and
for the robot lists it could allow a robot that the operator did not name.
"""

from collections.abc import Mapping
from pathlib import Path

from nuuops_perception.rpc.robot_authorizer import RobotAuthorizer
from nuuops_perception.rpc.server_binding import ServerBinding
from nuuops_perception.rpc.tls_files import TlsFiles

HOST_VARIABLE = "NUUOPS_PERCEPTION_HOST"
PORT_VARIABLE = "NUUOPS_PERCEPTION_PORT"
CERTIFICATE_VARIABLE = "NUUOPS_PERCEPTION_TLS_CERTIFICATE_FILE"
PRIVATE_KEY_VARIABLE = "NUUOPS_PERCEPTION_TLS_PRIVATE_KEY_FILE"
CLIENT_CA_VARIABLE = "NUUOPS_PERCEPTION_TLS_CLIENT_CA_FILE"
# Example: "nuuops-backend=nuusku,second-robot;test-bench=bench-robot".
CLIENT_ROBOTS_VARIABLE = "NUUOPS_PERCEPTION_CLIENT_ROBOTS"
# Example: "nuusku". These robots are for a client with no TLS on a loopback address.
PLAINTEXT_ROBOTS_VARIABLE = "NUUOPS_PERCEPTION_PLAINTEXT_ROBOTS"
# The file of the network weights. The file is not in Git.
WEIGHTS_VARIABLE = "NUUOPS_PERCEPTION_WEIGHTS"
# The static map that the wall filter uses. It must be the map that the laser poses refer to.
MAP_VARIABLE = "NUUOPS_PERCEPTION_MAP"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 50051

_TLS_VARIABLES = (CERTIFICATE_VARIABLE, PRIVATE_KEY_VARIABLE, CLIENT_CA_VARIABLE)
_CLIENT_SEPARATOR = ";"
_NAME_SEPARATOR = "="
_ROBOT_SEPARATOR = ","


def _setting(environment: Mapping[str, str], variable: str) -> str | None:
    # A deployment file passes a variable that is not set as an empty text.
    return environment.get(variable, "").strip() or None


def _read_port(environment: Mapping[str, str]) -> int:
    text = _setting(environment, PORT_VARIABLE)
    if text is None:
        return DEFAULT_PORT
    # isdecimal() alone also accepts digits of other scripts.
    if not (text.isascii() and text.isdecimal()):
        msg = f"{PORT_VARIABLE} must be a port number, got {text!r}"
        raise ValueError(msg)
    return int(text)


def _read_tls(environment: Mapping[str, str]) -> TlsFiles | None:
    files = [_setting(environment, variable) for variable in _TLS_VARIABLES]
    given = [file for file in files if file is not None]
    if not given:
        return None
    if len(given) != len(_TLS_VARIABLES):
        msg = f"set all of {', '.join(_TLS_VARIABLES)} or none of them"
        raise ValueError(msg)

    certificate_file, private_key_file, client_ca_file = given
    return TlsFiles(Path(certificate_file), Path(private_key_file), Path(client_ca_file))


def _parse_robots(text: str) -> frozenset[str]:
    names = (name.strip() for name in text.split(_ROBOT_SEPARATOR))
    return frozenset(name for name in names if name)


def _parse_client(entry: str) -> tuple[str, frozenset[str]]:
    client, separator, robots_text = entry.partition(_NAME_SEPARATOR)
    robots = _parse_robots(robots_text)
    # A second separator means that a comma stands between two clients.
    is_one_client = _NAME_SEPARATOR not in robots_text
    if not client.strip() or not separator or not robots or not is_one_client:
        msg = f"{CLIENT_ROBOTS_VARIABLE} needs entries such as client=robot, got {entry!r}"
        raise ValueError(msg)
    return client.strip(), robots


def read_binding(environment: Mapping[str, str]) -> ServerBinding:
    """Return where the server listens. The default is loopback with no TLS.

    Raises:
        ValueError: The port is not a number in range, only a part of the TLS files is
            given, or the host is not a loopback address and no TLS files are given.
    """
    host = _setting(environment, HOST_VARIABLE) or DEFAULT_HOST
    return ServerBinding(host, _read_port(environment), _read_tls(environment))


def read_authorizer(environment: Mapping[str, str]) -> RobotAuthorizer:
    """Return the robots of each client. With no setting, no client gets a robot.

    Raises:
        ValueError: An entry has no client name or no robot, or a client has two entries.
    """
    robots_by_client: dict[str, frozenset[str]] = {}
    entries = (_setting(environment, CLIENT_ROBOTS_VARIABLE) or "").split(_CLIENT_SEPARATOR)
    for entry in entries:
        if not entry.strip():
            continue

        client, robots = _parse_client(entry)
        if client in robots_by_client:
            msg = f"{CLIENT_ROBOTS_VARIABLE} names the client {client!r} twice"
            raise ValueError(msg)
        robots_by_client[client] = robots

    plaintext_robots = _parse_robots(_setting(environment, PLAINTEXT_ROBOTS_VARIABLE) or "")
    return RobotAuthorizer(robots_by_client, plaintext_robots)


def read_weights_path(environment: Mapping[str, str]) -> Path:
    """Return the file of the network weights. The server has no detector without it.

    Raises:
        ValueError: The variable is not set, or the file does not exist.
    """
    text = _setting(environment, WEIGHTS_VARIABLE)
    if text is None:
        msg = f"{WEIGHTS_VARIABLE} must name the weights file"
        raise ValueError(msg)

    path = Path(text)
    if not path.is_file():
        msg = f"{WEIGHTS_VARIABLE} names {path}, which is not a file"
        raise ValueError(msg)
    return path


def read_map_path(environment: Mapping[str, str]) -> Path | None:
    """Return the static map file, or None if the operator set no map.

    Raises:
        ValueError: The variable names something that is not a file.
    """
    text = _setting(environment, MAP_VARIABLE)
    if text is None:
        return None

    path = Path(text)
    if not path.is_file():
        msg = f"{MAP_VARIABLE} names {path}, which is not a file"
        raise ValueError(msg)
    return path
