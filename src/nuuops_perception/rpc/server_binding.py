"""Address of the server and its transport security."""

import ipaddress
from dataclasses import dataclass

import grpc
from grpc import aio

from nuuops_perception.rpc.tls_files import TlsFiles

MAX_PORT = 65535


def _is_loopback(host: str) -> bool:
    # Only a literal address counts. A name such as localhost needs a lookup, and the
    # answer of a lookup can change after this check.
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class ServerBinding:
    """Where the server listens. Without TLS it can listen only on a loopback address.

    Port 0 lets the operating system select a free port.

    Raises:
        ValueError: The port is out of range, or the host is not a literal loopback
            address and no TLS files are given.
    """

    host: str
    port: int
    tls: TlsFiles | None

    def __post_init__(self) -> None:
        if not 0 <= self.port <= MAX_PORT:
            msg = f"port must be from 0 to {MAX_PORT}, got {self.port}"
            raise ValueError(msg)
        if self.tls is None and not _is_loopback(self.host):
            msg = f"{self.host} is not a loopback address, so the TLS files are required"
            raise ValueError(msg)

    def bind(self, server: grpc.Server | aio.Server) -> int:
        """Open the port on the server and return its number.

        Raises:
            OSError: A TLS file cannot be read.
            ValueError: A TLS file is empty.
            RuntimeError: gRPC cannot open the port or cannot use the TLS files.
        """
        if self.tls is None:
            return server.add_insecure_port(self._address())
        return server.add_secure_port(self._address(), self.tls.server_credentials())

    def _address(self) -> str:
        is_ipv6_literal = ":" in self.host
        host = f"[{self.host}]" if is_ipv6_literal else self.host
        return f"{host}:{self.port}"
