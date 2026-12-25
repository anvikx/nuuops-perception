"""A watch must work on a real gRPC link, and must use its background again at the same place."""

import asyncio
from types import SimpleNamespace

import grpc
import pytest
from grpc import aio
from test_parked_tracking import PERSON_DISTANCE_MM, STABLE_SCANS, WALL_DISTANCE_MM
from test_track_service import (
    MISS_TOLERANCE_NS,
    ROBOT,
    SCENARIO_TIMEOUT_S,
    STREAM_ID,
    Client,
    assert_java_client_accepts,
)

from nuuops_perception.rpc.limits import CONFIRM_LIMIT_NS, MAX_STALE_TIMEOUT_NS
from nuuops_perception.rpc.perception_server import PerceptionServer
from nuuops_perception.rpc.robot_authorizer import RobotAuthorizer
from nuuops_perception.rpc.server_binding import ServerBinding
from nuuops_perception.wire.v1 import perception_pb2 as pb
from nuuops_perception.wire.v1 import perception_pb2_grpc as pb_grpc
from synthetic_room import PlacedNetwork, room_points_mm

PLACE = "stop-1"
PERSON = (PERSON_DISTANCE_MM, 0)
# The scans are 100 ms apart, so the scan with this sequence comes after 3 s of learning.
FIRST_SEARCH_SEQUENCE = 30
STOP_GRACE_S = 0.1


class WatchClient(Client):
    async def watch(self, place=PLACE):
        acquire = pb.AcquireTarget(
            center=pb.PositionMm(x_mm=PERSON_DISTANCE_MM, y_mm=0.0),
            radius_mm=400.0,
            robot_id=ROBOT,
            stream_id=STREAM_ID,
            stale_timeout_ns=MAX_STALE_TIMEOUT_NS,
            miss_tolerance_ns=MISS_TOLERANCE_NS,
            watch=pb.ParkedWatch(parked_place_id=place),
        )
        return (await self.send(acquire=acquire)).observation

    async def see(self, sequence, *people, laser_x_mm=0):
        frame = self.scan_frame(sequence, room_points_mm(*people, wall_mm=WALL_DISTANCE_MM))
        frame.laser_pose.x_mm = laser_x_mm
        return (await self.send(scan=frame)).observation

    async def learn(self):
        for sequence in range(FIRST_SEARCH_SEQUENCE):
            assert (await self.see(sequence)).search_state == pb.SEARCH_STATE_LEARNING
        assert (await self.see(FIRST_SEARCH_SEQUENCE)).search_state == pb.SEARCH_STATE_NOBODY

    async def end(self):
        await self.send(cancel=pb.CancelTracking())
        assert await self.closed_with() is grpc.StatusCode.OK


def assert_watch_fields_fit_the_status(seen):
    is_searching = seen.status == pb.TARGET_STATUS_ACQUIRING
    assert seen.HasField("search_state") == is_searching
    assert (seen.search_state != pb.SEARCH_STATE_UNSPECIFIED) == is_searching
    if seen.HasField("confirmation_left_ns"):
        assert seen.status == pb.TARGET_STATUS_AWAITING_CONFIRMATION
        assert 0 < seen.confirmation_left_ns <= CONFIRM_LIMIT_NS


def play(scenario):
    """Run the scenario against a server with a network that the scenario can change."""

    async def run():
        network = PlacedNetwork()
        server = PerceptionServer(
            network,
            ServerBinding("127.0.0.1", 0, tls=None),
            RobotAuthorizer({}, frozenset({ROBOT})),
            stop_grace_s=STOP_GRACE_S,
        )
        port = await server.start()
        clients = []
        try:
            async with aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                stage = SimpleNamespace(stub=pb_grpc.PerceptionStub(channel), now_ns=0)

                def connect():
                    clients.append(WatchClient(stage))
                    return clients[-1]

                await asyncio.wait_for(scenario(connect, network), SCENARIO_TIMEOUT_S)
        finally:
            await server.stop()

        for client in clients:
            assert_java_client_accepts(client.sent, client.replies)
            for reply in client.replies:
                assert_watch_fields_fit_the_status(reply.observation)

    asyncio.run(run())


def test_person_is_locked_only_after_the_request():
    async def scenario(connect, network):
        client = connect()
        assert (await client.watch()).search_state == pb.SEARCH_STATE_LEARNING
        await client.learn()

        network.people_mm = (PERSON,)
        entered = FIRST_SEARCH_SEQUENCE + 1
        first, *_, proposed = [
            await client.see(entered + index, PERSON) for index in range(STABLE_SCANS)
        ]
        assert first.search_state == pb.SEARCH_STATE_ONE_UNSTABLE
        assert proposed.status == pb.TARGET_STATUS_AWAITING_CONFIRMATION
        assert not proposed.HasField("confirmation_left_ns")

        confirm = pb.ConfirmTarget(candidate_id=proposed.candidate_id)
        early = (await client.send(confirm=confirm)).observation
        assert early.status == pb.TARGET_STATUS_AWAITING_CONFIRMATION

        request = pb.RequestConfirmation(candidate_id=proposed.candidate_id)
        requested = (await client.send(request_confirmation=request)).observation
        assert requested.HasField("confirmation_left_ns")

        locked = (await client.send(confirm=confirm)).observation
        assert locked.status == pb.TARGET_STATUS_LOCKED
        assert locked.candidate_id == proposed.candidate_id

        # After the lock a new pose is no reason to end or to learn again.
        followed = await client.see(entered + STABLE_SCANS, PERSON, laser_x_mm=51)
        assert followed.status == pb.TARGET_STATUS_LOCKED
        await client.end()

    play(scenario)


@pytest.mark.parametrize(
    ("place", "laser_x_mm", "state"),
    [
        (PLACE, 0, pb.SEARCH_STATE_NOBODY),
        ("stop-2", 0, pb.SEARCH_STATE_LEARNING),
        (PLACE, 51, pb.SEARCH_STATE_LEARNING),
    ],
    ids=["same place", "new place", "moved"],
)
def test_next_watch_learns_again_only_at_another_place(place, laser_x_mm, state):
    async def scenario(connect, _network):
        first = connect()
        await first.watch()
        await first.learn()
        await first.end()

        second = connect()
        await second.watch(place)
        assert (await second.see(0, laser_x_mm=laser_x_mm)).search_state == state
        await second.end()

    play(scenario)
