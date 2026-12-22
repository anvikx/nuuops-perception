# nuuops-perception

Python project for LiDAR perception in NuuOps. The first milestone is tracking one walking
person while Nuusku stays parked. The current core is synthetic-only. It has no robot
communication or motion, which the Java backend owns.

It pairs leg-shaped segments in 2D (XY) scans and tracks one operator-confirmed candidate
with Stone Soup. Detection is geometric only, so furniture with a similar shape can give a
false positive. The thresholds are experimental and not verified on robot data.

`create_session()` in `app/session_factory.py` wires a `PerceptionSession` to the leg detector
and the tracker. The caller drives its lifecycle:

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
proposed. The background applies to the search only. After the lock, leg-shaped
furniture close to the person can still cause `AMBIGUOUS`. In the synthetic scene this occurs
closer than about 0.7 m. Two people can count as one when the scan shows only three of their
legs.

The caller must call `interrupt(stream_id)` when a scan stream is interrupted. After `LOST`,
`AMBIGUOUS` or `STALE`, only `acquire()` starts a new search. The session is not thread safe.

After the setup below, run the synthetic parked-tracking scenario with:

```sh
uv run pytest tests/integration/test_parked_tracking.py --no-cov
```

## Diagnostics

Diagnostics are off by default. To see why a target was found, rejected or lost, give the
session a recorder:

```python
from nuuops_perception.app.session_factory import create_session
from nuuops_perception.service.diagnostic_recorder import DiagnosticRecorder

recorder = DiagnosticRecorder(capacity=100)
session = create_session(diagnostics=recorder)
# After some calls to observe():
frame = recorder.latest
```

Each `DiagnosticFrame` identifies its source scan and holds the segments, leg pairings,
prediction, measurements, filtered state and processing time from the same detection and
tracking pass. The recorder keeps the newest frames in memory and limits the entries in each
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
