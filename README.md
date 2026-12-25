# nuuops-perception

Python project for LiDAR perception in NuuOps. The first milestone is tracking one walking
person while Nuusku stays parked. The current core is synthetic-only. It has no robot
communication or motion, which the Java backend owns. The backend sends scans to the gRPC
server of this project (see Server).

It finds persons in 2D (XY) scans with the DR-SPAAM neural network on the CPU and tracks one
operator-confirmed person with Stone Soup. The laser must give 541 beams over 270 degrees.
Furniture can still give a false person. The limits are experimental, and tracking is not
verified with a real person or a moving robot.

The network needs a weights file that is not part of this repository. See Server for its
setting. The project is `Apache-2.0 AND GPL-3.0-only`, see `NOTICE`.

`create_session()` in `app/session_factory.py` wires a `PerceptionSession` to the person
detector and the tracker. The caller drives its lifecycle:

1. `acquire(stream_id, zone)` drops any target and starts a new search in the zone. Keep the
   zone empty for the first 3 seconds, while the session learns the static surroundings.
   The person steps in after that.
2. `observe(frame)` processes each scan.
3. `confirm(candidate_id)` locks the proposal that the operator accepted.
4. `current()` applies expiry and returns the latest observation. The session has no timer,
   so call it while no scans arrive.
5. `cancel()` drops the target.

`AWAITING_CONFIRMATION` and `LOCKED` tell what the position is based on. `MEASURED` means that
the processed scan shows the target. `PREDICTED` means that it does not: the position is
calculated from earlier scans, and `measurement_age_ns` is the scan time since the last match.
A predicted proposal cannot be confirmed.

`create_session()` accepts these limits in nanoseconds:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `background_duration_ns` | 3 s | Learning time after each `acquire()`. 0 turns it off. |
| `stable_duration_ns` | 200 ms | Time that a candidate must be stable before a proposal. |
| `miss_tolerance_ns` | 500 ms | Longest time without a match. 0 ends the target at the first miss. |
| `stale_timeout_ns` | 500 ms | Longest age of the newest accepted scan. |

A person who stands in the zone while the session learns becomes background and is not
proposed. The background applies to the search only. Two people in the zone give no proposal.

After the lock, a second detected person closer than 0.8 m to the last position of the target
ends the session with `AMBIGUOUS`. Furniture that the network reports as a person counts too.
Two people closer than about 0.5 m can give one detection between them.

The caller must call `interrupt(stream_id)` when a scan stream is interrupted. After `LOST`,
`AMBIGUOUS` or `STALE`, only `acquire()` starts a new search. The session is not thread safe.

After the setup below, run the synthetic parked-tracking scenario with:

```sh
uv run pytest tests/integration/test_parked_tracking.py --no-cov
```

The tests with the real network are skipped when `NUUOPS_PERCEPTION_WEIGHTS` is not set.

## Server

The server gives the core to the Java backend through the `Track` call of
`proto/nuuops_perception/wire/v1/perception.proto`. Each scan must have the laser pose, or the
call is refused. Start it with:

```sh
uv run python -m nuuops_perception.rpc.main
```

It reads these environment variables. A value that cannot be used stops the start.

| Variable | Default | Meaning |
| --- | --- | --- |
| `NUUOPS_PERCEPTION_WEIGHTS` | required | Weights file of the network. Its checksum is fixed in the code. |
| `NUUOPS_PERCEPTION_MAP` | none | Static map of the robot (`2D-Map`). It turns on the wall filter. |
| `NUUOPS_PERCEPTION_HOST` | `127.0.0.1` | Listen address. |
| `NUUOPS_PERCEPTION_PORT` | `50051` | Listen port. |
| `NUUOPS_PERCEPTION_TLS_CERTIFICATE_FILE` | none | Server certificate chain (PEM). |
| `NUUOPS_PERCEPTION_TLS_PRIVATE_KEY_FILE` | none | Private key of the server (PEM). |
| `NUUOPS_PERCEPTION_TLS_CLIENT_CA_FILE` | none | CA that signs the client certificates (PEM). |
| `NUUOPS_PERCEPTION_CLIENT_ROBOTS` | none | Robots of each client: `client=robot,robot;client=robot`. |
| `NUUOPS_PERCEPTION_PLAINTEXT_ROBOTS` | none | Robots of a client with no TLS: `robot,robot`. |

Set the three TLS files or none of them. With them the server uses mutual TLS, and a client is
the common name of its certificate. With none the server accepts only a loopback address.
With no robot setting, each call is refused.

One robot has one call at a time, and all calls share one inference thread. The server is
meant for one robot at a time, because one scan can take most of a scan period. The client
must wait for the reply to a scan before it sends the next one. The server
learns the surroundings for 3 seconds after each `AcquireTarget`, so keep the zone empty for
that time. A client that does not take a reply for 5 seconds loses its robot, and its
call closes with `DEADLINE_EXCEEDED` when it reads again. A second server on the same port
does not start. The server is tested
with synthetic scans only.

### Wall filter

The network can report a wall or a door frame as a person. With `NUUOPS_PERCEPTION_MAP` the
server drops a person if fewer than 10% of the scan points within 350 mm of it are more than
200 mm from a map point. The map must be the one that the laser poses refer to. The server
writes to the log at the start if the filter is on. Without the variable nothing is dropped.

Use the filter only with the simulator. It can also drop a real person near a wall. If that is
a second person close to the target, the session does not end with `AMBIGUOUS`. In a test with
simulator scans and a computed two-leg person, the filter kept 82% of the detections at 120 to
200 mm from a wall, 92% at 200 to 300 mm and all from 300 mm. A pose error of more than about
100 mm lets false persons through again. Before use on a real robot, test it with recordings
of real people near walls.

## Diagnostics

Diagnostics are off by default. To see why a target was found, rejected or lost, give the
session a recorder:

```python
from nuuops_perception.app.session_factory import create_session
from nuuops_perception.service.diagnostic_recorder import DiagnosticRecorder

recorder = DiagnosticRecorder(capacity=100)
# network is the result of DrSpaamLoader(weights_path).load().
session = create_session(network, diagnostics=recorder)
# After some calls to observe():
frame = recorder.latest
```

Each `DiagnosticFrame` identifies its source scan and holds the detected persons with their
scores, the best few rejected detections, the prediction, measurements, filtered state and
processing time from the same detection and tracking pass. The recorder keeps the newest frames in memory and limits the entries in each
one. Use one recorder per session, from the thread that owns the session.

Frames are history, not evidence of a current target. Expiry during `current()` or `confirm()`
adds no frame, so read the returned observation for the current status. After a target ends,
scans are not recorded until the next `acquire()`.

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
