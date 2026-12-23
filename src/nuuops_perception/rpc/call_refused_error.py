"""Refusal that ends a call."""

import grpc


class CallRefusedError(Exception):
    """The call must close with this gRPC status.

    The detail goes to the client, so it names the broken rule and no internal state.
    """

    def __init__(self, code: grpc.StatusCode, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
