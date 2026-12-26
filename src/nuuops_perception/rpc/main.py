"""Start of the perception server: python -m nuuops_perception.rpc.main."""

import asyncio
import logging
import os
import signal

import numpy as np
import torch
from numpy.typing import NDArray

from nuuops_perception.detection.dr_spaam_loader import DrSpaamLoader
from nuuops_perception.detection.dr_spaam_network import DrSpaamNetwork
from nuuops_perception.detection.map_file_reader import MapFileReader
from nuuops_perception.rpc.log_formatter import LogFormatter
from nuuops_perception.rpc.perception_server import PerceptionServer
from nuuops_perception.rpc.robot_authorizer import RobotAuthorizer
from nuuops_perception.rpc.server_binding import ServerBinding
from nuuops_perception.rpc.server_settings import (
    MAP_VARIABLE,
    read_authorizer,
    read_binding,
    read_map_path,
    read_weights_path,
)

_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)
# The fastest of 1, 2, 4 and 6 on the development Mac, which has 6 performance cores. The median
# there is 76 ms of a scan period of 102 ms. Measure again on the computer that runs the server.
_INFERENCE_THREADS = 6
_LOG = logging.getLogger(__name__)


async def serve(
    network: DrSpaamNetwork,
    binding: ServerBinding,
    authorizer: RobotAuthorizer,
    stop: asyncio.Event,
    map_points_mm: NDArray[np.float64] | None = None,
) -> None:
    """Serve until stop is set, then end the open calls and free the port.

    With map points, each tracking call drops the persons that the static map explains.
    """
    server = PerceptionServer(network, binding, authorizer, map_points_mm=map_points_mm)
    port = await server.start()
    security = "without TLS" if binding.tls is None else "with TLS"
    _LOG.info("the perception server listens on %s port %d %s", binding.host, port, security)
    try:
        await stop.wait()
    finally:
        await server.stop()
        _LOG.info("the perception server stopped")


async def _serve_until_signal(
    network: DrSpaamNetwork,
    binding: ServerBinding,
    authorizer: RobotAuthorizer,
    map_points_mm: NDArray[np.float64] | None,
) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for stop_signal in _STOP_SIGNALS:
        loop.add_signal_handler(stop_signal, stop.set)
    await serve(network, binding, authorizer, stop, map_points_mm)


def _read_map_points_mm() -> NDArray[np.float64] | None:
    path = read_map_path(os.environ)
    if path is None:
        _LOG.info("the wall filter is off, because %s is not set", MAP_VARIABLE)
        return None

    points_mm = MapFileReader(path).read_points_mm()
    _LOG.info("the wall filter is on, with %d points from %s", len(points_mm), path)
    return points_mm


def main() -> None:
    """Read the settings from the environment and serve until a stop signal.

    Raises:
        ValueError: A setting, the map file or the weights file cannot be used. The server
            does not start.
    """
    log_handler = logging.StreamHandler()
    log_handler.setFormatter(LogFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[log_handler])
    binding = read_binding(os.environ)
    authorizer = read_authorizer(os.environ)
    map_points_mm = _read_map_points_mm()
    torch.set_num_threads(_INFERENCE_THREADS)
    weights_path = read_weights_path(os.environ)
    network = DrSpaamLoader(weights_path).load()
    _LOG.info("the network is loaded from %s", weights_path)

    asyncio.run(_serve_until_signal(network, binding, authorizer, map_points_mm))


if __name__ == "__main__":
    main()
