"""A TLS client gets only the robots of its entry. An unknown transport gets none."""

import grpc
import pytest

from nuuops_perception.rpc.call_refused_error import CallRefusedError
from nuuops_perception.rpc.robot_authorizer import RobotAuthorizer

ROBOT = "nuusku"
# What gRPC reports for a connection with no TLS. test_mutual_tls proves both shapes.
NO_TLS = {"transport_security_type": [b"insecure"]}


def tls_peer(*names):
    return {"transport_security_type": [b"ssl"], "x509_common_name": list(names)}


def refusal(authorizer, auth_context, robot_id=ROBOT):
    with pytest.raises(CallRefusedError) as raised:
        authorizer.authorize(auth_context, robot_id)
    return raised.value.code


def test_named_client_gets_its_robot():
    authorizer = RobotAuthorizer({"nuuops": frozenset({ROBOT})})

    authorizer.authorize(tls_peer(b"nuuops"), ROBOT)


def test_named_client_gets_no_other_robot():
    authorizer = RobotAuthorizer({"nuuops": frozenset({ROBOT})})

    assert refusal(authorizer, tls_peer(b"nuuops"), "other") is grpc.StatusCode.PERMISSION_DENIED


def test_client_with_a_valid_certificate_but_no_entry_is_refused():
    # The certificate proves who the caller is, not which robot it can use.
    authorizer = RobotAuthorizer({"nuuops": frozenset({ROBOT})})

    assert refusal(authorizer, tls_peer(b"stranger")) is grpc.StatusCode.PERMISSION_DENIED


@pytest.mark.parametrize(
    "names", [(), (b"",), (b"nuuops", b"second")], ids=["none", "empty", "two"]
)
def test_tls_peer_with_no_single_name_is_not_authenticated(names):
    authorizer = RobotAuthorizer({"nuuops": frozenset({ROBOT})})

    assert refusal(authorizer, tls_peer(*names)) is grpc.StatusCode.UNAUTHENTICATED


def test_name_that_is_not_text_matches_no_client():
    authorizer = RobotAuthorizer({"nuuops": frozenset({ROBOT})})

    assert refusal(authorizer, tls_peer(b"\xff\xfe")) is grpc.StatusCode.PERMISSION_DENIED


def test_name_that_is_not_text_does_not_match_the_replacement_character():
    # A lenient decode turns each invalid byte into U+FFFD, which a configured name can hold.
    authorizer = RobotAuthorizer({"\ufffd": frozenset({ROBOT})})

    assert refusal(authorizer, tls_peer(b"\xff")) is grpc.StatusCode.PERMISSION_DENIED


def test_later_change_of_the_given_configuration_does_not_add_a_client():
    # The check for an empty name runs once, so the authorizer must keep its own copy.
    robots_by_client = {"nuuops": frozenset({ROBOT})}
    authorizer = RobotAuthorizer(robots_by_client)

    robots_by_client["stranger"] = frozenset({ROBOT})

    assert refusal(authorizer, tls_peer(b"stranger")) is grpc.StatusCode.PERMISSION_DENIED


@pytest.mark.parametrize("robot_id", [ROBOT, "robot of a TLS client", "not configured"])
def test_peer_with_no_tls_gets_each_robot(robot_id):
    # Only a loopback binding has such a peer, see ServerBinding.
    authorizer = RobotAuthorizer({"nuuops": frozenset({"robot of a TLS client"})})

    authorizer.authorize(NO_TLS, robot_id)


def test_empty_configuration_allows_no_tls_peer():
    authorizer = RobotAuthorizer({})

    assert refusal(authorizer, tls_peer(b"nuuops")) is grpc.StatusCode.PERMISSION_DENIED


@pytest.mark.parametrize(
    "auth_context",
    [
        {},
        {"transport_security_type": []},
        {"transport_security_type": [b"tls"]},
        {"transport_security_type": [b"insecure", b"ssl"]},
        {"transport_security_type": [b"ssl", b"insecure"], "x509_common_name": [b"nuuops"]},
        {"x509_common_name": [b"nuuops"]},
    ],
    ids=[
        "empty",
        "no transport",
        "unknown transport",
        "two transports",
        "TLS first of two transports",
        "name only",
    ],
)
def test_peer_with_an_unknown_transport_is_not_authenticated(auth_context):
    # Only a transport that the server can name gets a robot. Other shapes get none.
    authorizer = RobotAuthorizer({"nuuops": frozenset({ROBOT})})

    assert refusal(authorizer, auth_context) is grpc.StatusCode.UNAUTHENTICATED


def test_client_with_an_empty_name_is_refused_in_the_configuration():
    # gRPC reports an empty name for a certificate with no common name.
    with pytest.raises(ValueError, match="empty"):
        RobotAuthorizer({"": frozenset({ROBOT})})
