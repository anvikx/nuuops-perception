"""Server settings that the operator gives in the environment.

A value that cannot be used stops the start. The server does not use a default in its
place, because that would hide a typing error.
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
# The file of the network weights, when it is not at DEFAULT_WEIGHTS_PATH.
WEIGHTS_VARIABLE = "NUUOPS_PERCEPTION_WEIGHTS"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 50051
# In the repository folder. The file is not in Git and not in the wheel, so it can be absent.
DEFAULT_WEIGHTS_PATH = (
    Path(__file__).parents[3] / "captures" / "weights" / "ckpt_jrdb_ann_ft_dr_spaam_e20.pth"
)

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
    """Return the robots of each TLS client. With no setting, no TLS client gets a robot.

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

    return RobotAuthorizer(robots_by_client)


def read_weights_path(environment: Mapping[str, str]) -> Path:
    """Return the file of the network weights. The server has no detector without it.

    Raises:
        ValueError: The file that the variable names, or the default file, does not exist.
    """
    text = _setting(environment, WEIGHTS_VARIABLE)
    path = DEFAULT_WEIGHTS_PATH if text is None else Path(text)
    if not path.is_file():
        msg = f"no weights file at {path}: put it there or name it in {WEIGHTS_VARIABLE}"
        raise ValueError(msg)
    return path
