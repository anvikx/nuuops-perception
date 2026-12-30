# nuuops-perception

Python project for LiDAR perception in NuuOps. The first milestone is tracking one walking
person while Nuusku stays parked. This project has no robot communication or motion, which the
Java backend owns. The backend sends scans to the gRPC server of this project (see
[Server](docs/server.md)).

It finds persons in 2D (XY) scans with the DR-SPAAM neural network on the CPU and tracks one
operator-confirmed person with Stone Soup. The laser must give 541 beams over 270 degrees.
Furniture can still give a false person. The limits are experimental. The server ran with scans
from the real robot, but tracking is not verified with a real person or a moving robot.

The network needs a weights file that is not part of this repository. See [Server](docs/server.md) for
its setting. The project is `Apache-2.0 AND GPL-3.0-only`, see `NOTICE`.

## Quick start

Use Python 3.13 and uv. From the repository root, install the project and run the synthetic
parked-tracking scenario:

```sh
uv sync --locked
uv run pytest tests/integration/test_parked_tracking.py --no-cov
```

The tests with the real network are skipped when `NUUOPS_PERCEPTION_WEIGHTS` is not set.

Start the server on `127.0.0.1:50051`:

```sh
uv run python -m nuuops_perception.rpc.main
```

## Documentation

| Page | Content |
| --- | --- |
| [How it works](docs/how-it-works.md) | From a scan to a tracked person: background, detection, tracking, lock |
| [Server](docs/server.md) | Settings, the `Track` call and its time limits |
| [Parked watch](docs/parked-watch.md) | Search with no time limit while the robot is parked |
| [Wall filter](docs/wall-filter.md) | Use of the static map, and its risks |
| [Server log](docs/server-log.md) | What the server logs, and how to read a slow answer |
| [Session API](docs/session-api.md) | Use of the core from Python, its limits and diagnostics |

## Code layout

Imports go down only: a package can import the packages below it. `lint-imports` checks this.

```mermaid
flowchart TD
    rpc["rpc: gRPC server, limits, authorization"] --> app["app: creates the session"]
    app --> service["service: session, background, diagnostics"]
    app --> detection["detection: DR-SPAAM, wall filter"]
    app --> tracking["tracking: Stone Soup"]
    service --> port["port: interfaces"]
    detection --> port
    tracking --> port
    port --> model["model: scans, observations, states"]
    rpc --> wire["wire: generated from the proto file"]
```

`service`, `detection` and `tracking` do not import each other. Only `rpc` imports `wire`.

## Development

Use Python 3.13 and uv. From the repository root, run:

```sh
uv sync --locked
uv run pre-commit install
```

## Checks

```sh
uv run ruff format --check
uv run ruff check
uv run mypy
uv run lint-imports
uv run python tools/check_structure.py src/nuuops_perception
uv run pytest
uv build
```
