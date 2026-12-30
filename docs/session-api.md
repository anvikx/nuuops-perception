# Session API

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

The caller must call `interrupt(stream_id)` when a scan stream is interrupted. The session is not
thread safe.

`AWAITING_CONFIRMATION` and `LOCKED` tell what the position is based on. `MEASURED` means that
the processed scan shows the target. `PREDICTED` means that it does not: the position is
calculated from earlier scans, and `measurement_age_ns` is the scan time since the last match.
A predicted proposal cannot be confirmed.

`create_session()` accepts these limits in nanoseconds:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `background_duration_ns` | 3 s | Learning time after each `acquire()`. 0 turns it off. |
| `stable_duration_ns` | 200 ms | Time that a candidate must be stable before a proposal. |
| `miss_tolerance_ns` | 500 ms | Longest time without a match. 0 ends the target at the first miss. After the lock, a scan that shows the legs is not a miss. |
| `stale_timeout_ns` | 500 ms | Longest age of the newest accepted scan. |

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
