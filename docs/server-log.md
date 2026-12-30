# Server log

The server writes its log to the standard error output. Each line has the time with its zone, as
in the NuuOps log, the level, the module and the message:

```text
2026-12-25T23:26:26.913+02:00 INFO    track_call         robot nuusku: the candidate 1e726de1585b4f4a956fd8eadf4630f7 is at (5550, 652)
2026-12-25T23:28:58.378+02:00 WARNING inference_worker   a core job still runs after its call ended, so new calls are refused
```

It has lines for:

* The start: the weights file, the address and if TLS is on.
* Each call: its start with the zone, if the wall filter is on, each new or dropped candidate,
  each request to confirm, the lock, and the end with its reason.
* The surroundings of a watch: learned, or known from an earlier watch, and the kept position of
  the last locked person.
* The cause of an end: the gap in the scans, or for `LOST` and `AMBIGUOUS` the position and the
  score of the nearest persons. For `LOST` also the time without a match.
* A follow that continues on the legs because the detector missed the target, and the time until
  the detector found the target again.
* A candidate that a watch drops because its scan is too old: the age of the scan and the time
  of the search.
* Each refused call, with its gRPC status.
* Each scan answer that took 200 ms or more from the receipt of the scan to the send of the
  answer, with the time of each step.
* At the end of a call, the scan that is still open and the last answer with a `MEASURED`
  position. If the core job still ran, one more line gives its times when it ends.

A slow answer looks like this, on one line:

```text
slow answer to scan 255, 356 ms (LOCKED, MEASURED): came 12 ms after the last reply, 0 skipped
before it, age at send 20 ms; start wait 7 ms, core 341 ms with detection 330 ms, loop wait 5 ms,
send 3 ms
```

* `start wait`: from the receipt to the start of the core job.
* `core`: the core job. `detection` is its part for the network with the work before and after it,
  and the wall filter.
* `loop wait`: from the end of the core job until the event loop takes the answer.
* `send`: until gRPC took the reply. The client can get it later.
* `skipped`: scans that the client did not send, from the jump in the sequence.

The server cannot see how long a scan waited in the gRPC transport or in the client after its
`age_at_send_ns`. A scan that came 0 ms after the last reply can be one that waited.

The last line of a call shows the speed of the server, for example `answered scans: 120, slowest
260 ms, one without an answer after 169 ms`. `the call closed with no terminal observation` before
it means that the server did not end the call: the client left, or the call failed or was refused.
