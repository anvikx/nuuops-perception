"""Start of the perception server: python -m nuuops_perception.rpc.main."""

import asyncio
import logging
import os
import signal

from nuuops_perception.rpc.perception_server import PerceptionServer
from nuuops_perception.rpc.robot_authorizer import RobotAuthorizer
from nuuops_perception.rpc.server_binding import ServerBinding
from nuuops_perception.rpc.server_settings import read_authorizer, read_binding

_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)
_LOG = logging.getLogger(__name__)


async def serve(binding: ServerBinding, authorizer: RobotAuthorizer, stop: asyncio.Event) -> None:
    """Serve until stop is set, then end the open calls and free the port."""
    server = PerceptionServer(binding, authorizer)
    port = await server.start()
    _LOG.info("the perception server listens on %s port %d", binding.host, port)
    try:
        await stop.wait()
    finally:
        await server.stop()
        _LOG.info("the perception server stopped")


async def _serve_until_signal(binding: ServerBinding, authorizer: RobotAuthorizer) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for stop_signal in _STOP_SIGNALS:
        loop.add_signal_handler(stop_signal, stop.set)
    await serve(binding, authorizer, stop)


def main() -> None:
    """Read the settings from the environment and serve until a stop signal.

    Raises:
        ValueError: A setting cannot be used. The server does not start.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    asyncio.run(_serve_until_signal(read_binding(os.environ), read_authorizer(os.environ)))


if __name__ == "__main__":
    main()
