"""Files of the server identity and of the trusted clients."""

from dataclasses import dataclass
from pathlib import Path

import grpc


def _read_not_empty(file: Path) -> bytes:
    content = file.read_bytes()
    if not content:
        msg = f"{file} is empty"
        raise ValueError(msg)
    return content


@dataclass(frozen=True, slots=True)
class TlsFiles:
    """PEM files for mutual TLS. The operator supplies them.

    The server gives robots by the common name of the client certificate. Thus the client
    CA file must hold only a CA that gives each client its own name and nothing else. A
    self-signed client certificate in this file is a CA: the holder of its key can sign
    a certificate with the name of another client.
    """

    certificate_file: Path
    private_key_file: Path
    client_ca_file: Path

    def server_credentials(self) -> grpc.ServerCredentials:
        """Read the files. A client with no certificate from the client CA cannot connect.

        Raises:
            OSError: A file cannot be read. The server must not start.
            ValueError: A file is empty. With an empty client CA file the server would
                start and then refuse each client.
        """
        key_and_certificate = (
            _read_not_empty(self.private_key_file),
            _read_not_empty(self.certificate_file),
        )
        return grpc.ssl_server_credentials(
            [key_and_certificate],
            root_certificates=_read_not_empty(self.client_ca_file),
            require_client_auth=True,
        )
