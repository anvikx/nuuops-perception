"""The gRPC server with the perception core behind it."""

from functools import partial

import numpy as np
from grpc import aio
from numpy.typing import NDArray

from nuuops_perception.app.session_factory import create_session
from nuuops_perception.detection.dr_spaam_network import DrSpaamNetwork
from nuuops_perception.rpc.inference_worker import InferenceWorker
from nuuops_perception.rpc.perception_service import PerceptionService
from nuuops_perception.rpc.robot_authorizer import RobotAuthorizer
from nuuops_perception.rpc.server_binding import ServerBinding
from nuuops_perception.service.background_memory import BackgroundMemory
from nuuops_perception.service.perception_session import PerceptionSession
from nuuops_perception.wire.v1 import perception_pb2_grpc as pb_grpc

# Open calls get this time to end before the server cancels them.
STOP_GRACE_S = 5
# gRPC lets two processes share one port by default. Two servers would each give the same
# robot a call, so a second server on the port must not start.
_SERVER_OPTIONS = (("grpc.so_reuseport", 0),)


def _create_session(
    network: DrSpaamNetwork,
    map_points_mm: NDArray[np.float64] | None,
    backgrounds: BackgroundMemory,
    stale_timeout_ns: int,
    miss_tolerance_ns: int,
) -> PerceptionSession:
    # The session and the service both use the default monotonic clock.
    return create_session(
        network,
        map_points_mm=map_points_mm,
        stale_timeout_ns=stale_timeout_ns,
        miss_tolerance_ns=miss_tolerance_ns,
        backgrounds=backgrounds,
    )


class PerceptionServer:
    """Owns the asyncio server and the inference worker. Start and stop it one time.

    Create and use it in a running event loop.
    """

    def __init__(
        self,
        network: DrSpaamNetwork,
        binding: ServerBinding,
        authorizer: RobotAuthorizer,
        stop_grace_s: float = STOP_GRACE_S,
        map_points_mm: NDArray[np.float64] | None = None,
    ) -> None:
        self._binding = binding
        self._stop_grace_s = stop_grace_s
        self._worker = InferenceWorker()
        self._server = aio.server(options=_SERVER_OPTIONS)
        # Only core jobs touch the memory, and they all run on the one thread of the worker.
        backgrounds = BackgroundMemory()
        session_factory = partial(_create_session, network, map_points_mm, backgrounds)
        service = PerceptionService(authorizer, self._worker, session_factory)
        pb_grpc.add_PerceptionServicer_to_server(service, self._server)

    async def start(self) -> int:
        """Open the port and serve. Return the port number.

        Raises:
            OSError: A TLS file cannot be read.
            ValueError: A TLS file is empty.
            RuntimeError: gRPC cannot open the port or cannot use the TLS files.
        """
        port = self._binding.bind(self._server)
        await self._server.start()
        return port

    async def stop(self) -> None:
        """Refuse new calls, end the open calls and release the inference thread.

        The thread ends after the core job that runs. Python waits for that job before
        the program exits.
        """
        await self._server.stop(self._stop_grace_s)
        self._worker.shutdown()
