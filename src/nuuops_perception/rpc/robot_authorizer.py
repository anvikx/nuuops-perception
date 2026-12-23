"""Decision whether a peer can open a call for a robot."""

from collections.abc import Iterable, Mapping

import grpc

from nuuops_perception.rpc.call_refused_error import CallRefusedError

# Keys and values of the gRPC auth context. test_mutual_tls reads them from real links.
TRANSPORT_KEY = "transport_security_type"
COMMON_NAME_KEY = "x509_common_name"
TLS_TRANSPORT = b"ssl"
INSECURE_TRANSPORT = b"insecure"


class RobotAuthorizer:
    """Allows a robot only for a peer that the configuration names.

    A TLS peer is identified by the common name of its verified client certificate.
    A peer with no TLS exists only on a loopback binding, and it gets only the robots
    of the plaintext list. An empty configuration allows nobody.

    The common name is a safe identity only when each certificate that the client CA
    file trusts comes from a CA that gives a client only its own name (see TlsFiles).
    gRPC reports one common name of a certificate, so that CA must also sign no
    certificate with a second common name.

    Raises:
        ValueError: A client name is empty. gRPC reports an empty name for a certificate
            with no common name, so that name must not select robots.
    """

    def __init__(
        self,
        robots_by_client: Mapping[str, frozenset[str]],
        plaintext_robots: frozenset[str],
    ) -> None:
        if "" in robots_by_client:
            msg = "a client name must not be empty"
            raise ValueError(msg)

        # The names are compared as bytes, so a certificate name that is not valid text
        # cannot become equal to a configured name through a lenient decode.
        self._robots_by_client = {
            client.encode(): robots for client, robots in robots_by_client.items()
        }
        self._plaintext_robots = plaintext_robots

    def authorize(self, auth_context: Mapping[str, Iterable[bytes]], robot_id: str) -> None:
        """Accept the peer for the robot or refuse the call.

        Raises:
            CallRefusedError: UNAUTHENTICATED when the transport is not known or a TLS
                peer has no single certificate name, PERMISSION_DENIED when the peer is
                not allowed for this robot.
        """
        if robot_id not in self._allowed_robots(auth_context):
            detail = "the caller is not allowed for this robot"
            raise CallRefusedError(grpc.StatusCode.PERMISSION_DENIED, detail)

    def _allowed_robots(self, auth_context: Mapping[str, Iterable[bytes]]) -> frozenset[str]:
        transport = list(auth_context.get(TRANSPORT_KEY, ()))
        if transport == [INSECURE_TRANSPORT]:
            return self._plaintext_robots

        if transport != [TLS_TRANSPORT]:
            detail = "the transport security of the caller is not known"
            raise CallRefusedError(grpc.StatusCode.UNAUTHENTICATED, detail)

        names = list(auth_context.get(COMMON_NAME_KEY, ()))
        has_one_name = len(names) == 1 and names[0] != b""
        if not has_one_name:
            detail = "the client certificate has no single common name"
            raise CallRefusedError(grpc.StatusCode.UNAUTHENTICATED, detail)

        return self._robots_by_client.get(names[0], frozenset())
