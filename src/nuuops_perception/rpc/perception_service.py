"""gRPC service that connects the Track call to the perception core."""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from time import monotonic_ns

import grpc
from google.protobuf.message import DecodeError
from grpc import aio

from nuuops_perception.rpc.call_refused_error import CallRefusedError
from nuuops_perception.rpc.client_event_checker import ClientEventChecker
from nuuops_perception.rpc.inference_worker import InferenceWorker
from nuuops_perception.rpc.robot_authorizer import RobotAuthorizer
from nuuops_perception.rpc.robot_slots import RobotSlots
from nuuops_perception.rpc.track_call import CoreJob, SessionFactory, TrackCall
from nuuops_perception.wire.v1 import perception_pb2 as pb
from nuuops_perception.wire.v1 import perception_pb2_grpc as pb_grpc

NS_PER_S = 1_000_000_000
# A reply is small, so a send that takes this long means that the client does not read.
SEND_LIMIT_S = 5.0

_LOG = logging.getLogger(__name__)

type _Context = aio.ServicerContext[pb.ClientEvent, pb.ServerEvent]


class PerceptionService(pb_grpc.PerceptionServicer):
    """Serves Track on an asyncio server.

    The call sends one reply for each client event and reads the next event only after
    that reply, so the core gets one scan at a time and in order. Events that a client sends
    before that wait in the gRPC transport. It can hold megabytes before it stops the client, and
    the age of a scan does not include that wait. So the client must send one scan and wait
    for its reply.

    A time limit ends the call also while the client is silent or the core is busy, and the
    send limit ends it when the client does not take a reply.

    The session factory must use the clock of this service.
    """

    def __init__(
        self,
        authorizer: RobotAuthorizer,
        worker: InferenceWorker,
        session_factory: SessionFactory,
        clock_ns: Callable[[], int] = monotonic_ns,
        send_limit_s: float = SEND_LIMIT_S,
    ) -> None:
        self._authorizer = authorizer
        self._worker = worker
        self._session_factory = session_factory
        self._clock_ns = clock_ns
        self._send_limit_s = send_limit_s
        self._slots = RobotSlots()

    # The name comes from the schema. The method writes each reply itself, because a
    # generator cannot bound the send. The generated base class knows only the generator.
    async def Track(  # type: ignore[override]  # noqa: N802
        self, request_iterator: AsyncIterator[pb.ClientEvent], context: _Context
    ) -> None:
        call = TrackCall(self._slots, self._session_factory, self._clock_ns)
        refusal: CallRefusedError | None = None
        try:
            async for reply in self._replies(call, request_iterator, context):
                await self._send(reply, context)
                call.sent(self._clock_ns())
        except CallRefusedError as refused:
            refusal = refused
            _LOG.warning(
                "a Track call from %s is refused with %s: %s",
                context.peer(),
                refused.code.name,
                refused.detail,
            )
        # Each failure of the core must close the call, and its text can hold internal
        # state, so the client gets only the status. A cancelled call is no Exception.
        except Exception:  # noqa: BLE001
            _LOG.exception("the Track call failed")
            refusal = CallRefusedError(grpc.StatusCode.INTERNAL, "")
        finally:
            # A job that still runs made the worker not ready before this release.
            call.close()

        # The abort comes after the release, because gRPC completes it only when the
        # client takes the status, and a client that does not read must not keep the robot.
        if refusal is not None:
            await context.abort(refusal.code, refusal.detail)

    async def _send(self, reply: pb.ServerEvent, context: _Context) -> None:
        try:
            await asyncio.wait_for(context.write(reply), self._send_limit_s)
        except TimeoutError:
            detail = "the client does not take the replies"
            raise CallRefusedError(grpc.StatusCode.DEADLINE_EXCEEDED, detail) from None

    async def _replies(
        self, call: TrackCall, events: AsyncIterator[pb.ClientEvent], context: _Context
    ) -> AsyncIterator[pb.ServerEvent]:
        checker = ClientEventChecker()
        while not call.is_ended:
            event = await self._next_event(call, events)
            receipt_ns = self._clock_ns()
            expired = call.expire(receipt_ns)
            if expired is not None:
                yield expired
                return
            if event is None:
                return

            checker.check(event)
            if event.HasField("acquire"):
                self._admit(event.acquire, context)
            yield await self._answer(call, call.begin(event, receipt_ns))

    async def _next_event(
        self, call: TrackCall, events: AsyncIterator[pb.ClientEvent]
    ) -> pb.ClientEvent | None:
        """Return the next event, or None when the client sends no more or a limit is reached."""
        reading = asyncio.ensure_future(anext(events, None))
        try:
            while not reading.done() and self._left_s(call) > 0:
                await asyncio.wait({reading}, timeout=self._left_s(call))
            return reading.result() if reading.done() else None
        except DecodeError:
            detail = "the message is not a ClientEvent"
            raise CallRefusedError(grpc.StatusCode.INVALID_ARGUMENT, detail) from None
        finally:
            reading.cancel()

    def _admit(self, acquire: pb.AcquireTarget, context: _Context) -> None:
        self._authorizer.authorize(context.auth_context(), acquire.robot_id)
        if not self._worker.is_ready():
            detail = "the service is busy with an ended call"
            raise CallRefusedError(grpc.StatusCode.UNAVAILABLE, detail)

    async def _answer(self, call: TrackCall, job: CoreJob) -> pb.ServerEvent:
        """Run the job and return its reply, or the terminal event of a limit reached first."""
        # A scan that was too old at receipt ends the call here, and its job does not start. In
        # a watch before the lock such a scan does not end the call.
        expired = call.expire(self._clock_ns())
        if expired is not None:
            return expired

        running = self._worker.start(job)
        waiting = asyncio.wrap_future(running)
        try:
            while True:
                await asyncio.wait({waiting}, timeout=self._left_s(call))
                if waiting.done():
                    return call.finish(waiting.result(), self._clock_ns())

                expired = call.expire(self._clock_ns())
                if expired is not None:
                    return expired
        finally:
            waiting.cancel()
            self._worker.settle(running)

    def _left_s(self, call: TrackCall) -> float:
        left_ns = call.next_deadline_ns() - self._clock_ns()
        return max(left_ns, 0) / NS_PER_S
