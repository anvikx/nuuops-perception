"""The service must free the robot of a client that does not take the replies.

The test drives the handler with a call double, because a real client fills its flow
control window only after thousands of replies. The double keeps the abort open, as gRPC
does until that client reads, cancels or disconnects.
"""

import asyncio

import grpc

from nuuops_perception.rpc.inference_worker import InferenceWorker
from nuuops_perception.rpc.perception_service import PerceptionService
from nuuops_perception.rpc.robot_authorizer import TRANSPORT_KEY, RobotAuthorizer
from nuuops_perception.wire.v1 import perception_pb2 as pb

ROBOT = "nuusku"
SEND_LIMIT_S = 0.01
SCENARIO_TIMEOUT_S = 10


class AbortedError(Exception):
    """Stands in for the exception with which gRPC leaves the handler after an abort."""


class CallDouble:
    """The server side of one call. A deaf call completes no send and no abort."""

    def __init__(self, *, is_deaf):
        self.is_deaf = is_deaf
        self.replies = []
        self.abort_code = None
        self.abort_started = asyncio.Event()

    def auth_context(self):
        return {TRANSPORT_KEY: [b"insecure"]}

    def peer(self):
        return "ipv4:127.0.0.1:50000"

    async def write(self, reply):
        if self.is_deaf:
            await asyncio.Event().wait()
        self.replies.append(reply)

    async def abort(self, code, _details=""):
        self.abort_code = code
        self.abort_started.set()
        if self.is_deaf:
            await asyncio.Event().wait()
        raise AbortedError


async def acquisition():
    yield pb.ClientEvent(
        request_id=1,
        acquire=pb.AcquireTarget(
            center=pb.PositionMm(x_mm=1600.0, y_mm=0.0),
            radius_mm=400.0,
            robot_id=ROBOT,
            stream_id=7,
            stale_timeout_ns=500_000_000,
            miss_tolerance_ns=0,
        ),
    )


def test_client_that_does_not_read_loses_the_robot(session):
    """Without a bound on the send, no time limit runs and the robot stays taken."""

    async def scenario():
        worker = InferenceWorker()
        service = PerceptionService(
            RobotAuthorizer({}, frozenset({ROBOT})),
            worker,
            lambda _stale_ns, _miss_ns, _map_mm: session,
            send_limit_s=SEND_LIMIT_S,
        )
        deaf = CallDouble(is_deaf=True)
        after = CallDouble(is_deaf=False)
        deaf_call = asyncio.ensure_future(service.Track(acquisition(), deaf))
        try:
            await deaf.abort_started.wait()
            await service.Track(acquisition(), after)
        finally:
            deaf_call.cancel()
            worker.shutdown()
        return deaf, after

    deaf, after = asyncio.run(asyncio.wait_for(scenario(), SCENARIO_TIMEOUT_S))

    assert deaf.abort_code is grpc.StatusCode.DEADLINE_EXCEEDED
    assert after.abort_code is None
    assert [reply.observation.status for reply in after.replies] == [pb.TARGET_STATUS_ACQUIRING]
