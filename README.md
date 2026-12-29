# nuuops-perception

Python project for LiDAR perception in NuuOps. The first milestone is tracking one walking
person while Nuusku stays parked. The current core is synthetic-only. It has no robot
communication or motion, which the Java backend owns. The backend sends scans to the gRPC
server of this project (see [Server](#server)).

It finds persons in 2D (XY) scans with the DR-SPAAM neural network on the CPU and tracks one
operator-confirmed person with Stone Soup. The laser must give 541 beams over 270 degrees.
Furniture can still give a false person. The limits are experimental, and tracking is not
verified with a real person or a moving robot.

The network needs a weights file that is not part of this repository. See [Server](#server) for
its setting. The project is `Apache-2.0 AND GPL-3.0-only`, see `NOTICE`.

## Quick start

Use Python 3.13 and uv. From the repository root, install the project and run the synthetic
parked-tracking scenario:

```sh
uv sync --locked
uv run pytest tests/integration/test_parked_tracking.py --no-cov
```

The tests with the real network are skipped when `NUUOPS_PERCEPTION_WEIGHTS` is not set.

## How it works

Each scan is a list of points in map millimetres, together with the pose of the laser. The
session handles a scan in one of two ways:

* **Search**, before the lock. The session removes the static surroundings from the scan. Then it
  looks for exactly one person in the acquisition zone.
* **Follow**, after the lock. The session uses the full scan and matches the detected persons to
  the target. The background and the zone do not apply.

```mermaid
flowchart TD
    scan["ScanFrame: points and laser pose"] --> fresh{"New and fresh?"}
    fresh -- "other stream or out of order" --> ignored["Scan ignored"]
    fresh -- "too old, or gap in the stream" --> stale["STALE, or in a watch before the lock: drop the candidate and search"]
    fresh -- "yes" --> locked{"Target locked?"}

    subgraph search ["Search"]
        learning{"Background learned?"}
        learn["Count the occupied cells"]
        foreground["Remove the background points"]
        detectSearch["Detect persons"]
        zone["Keep the persons in the zone"]
        stable{"One stable person?"}
        learning -- "no" --> learn
        learning -- "yes" --> foreground --> detectSearch --> zone --> stable
    end

    subgraph follow ["Follow"]
        detectFollow["Detect persons in the full scan"]
        associate{"Match to the target"}
        detectFollow --> associate
    end

    locked -- "no" --> learning
    locked -- "yes" --> detectFollow

    learn --> acquiring["ACQUIRING"]
    stable -- "not yet" --> acquiring
    stable -- "yes" --> awaiting["AWAITING_CONFIRMATION"]
    associate -- "one match" --> measured["LOCKED, MEASURED"]
    associate -- "no match, in tolerance" --> predicted["LOCKED, PREDICTED"]
    associate -- "no match for too long" --> lost["LOST"]
    associate -- "second person too near" --> ambiguous["AMBIGUOUS"]
```

One detector serves both ways, so its scan memory continues from the search into the lock. Each
`acquire()` makes a new detector.

### 1. Background

Code: `service/scan_background.py`

The robot is parked, so furniture and walls fill the same places in each scan. The session learns
these places first:

1. For the first 3 seconds of scan time (the default), divide the map into cells of 50 mm. Count the scans that
   have a point in each cell. The detector does not run in this time.
2. A cell is background if at least 30% of these scans have a point in it. A person who only
   crosses a cell fills it for fewer scans.
3. Add the 8 neighbours of each background cell, because sensor noise can move a point across the
   edge of its cell.
4. Remove each point in a background cell from the later scans of the search.

A person who stands in the zone while the session learns becomes background and is not proposed.
The exception is a person whom an earlier watch of the robot locked, see
[Parked watch](#parked-watch).

### 2. Person detection

Code: `detection/`

The detector gives the centre and the score of each person in the scan.

```mermaid
flowchart TD
    points["Map points and laser pose"] --> grid["Beam grid: 541 ranges"]
    grid --> cut["Cutouts: 541 x 56"]
    cut --> early["Convolution blocks 1 and 2: 541 x 256 x 14"]
    early --> gate["Spatial attention"]
    memory[("Scan memory: 541 x 256 x 14")] -- "previous scan" --> gate
    gate -- "new memory" --> memory
    gate --> late["Convolution blocks 3 and 4, then mean: 541 x 128"]
    late --> score["Score of each beam"]
    late --> offset["Offset of each beam to the person centre"]
    score --> suppress["Keep the best centre within 0.5 m"]
    offset --> suppress
    suppress --> limits["Keep score of 0.9 or more, 10 m or nearer"]
    limits --> wall["Optional wall filter"]
    wall --> persons["Persons in map millimetres"]
```

1. **Beam grid** (`beam_grid.py`). The network reads one range for each beam, from -135 to 135
   degrees in steps of 0.5 degrees. The grid converts the map points back to the laser frame and
   keeps the nearest point of each beam. A beam with no point gets 29.99 m. The heading of the pose
   has whole degrees only, so the grid estimates the remaining angle from the points.
2. **Cutouts** (`scan_cutter.py`). Each beam gets a window that is 1 m wide at the range of the
   beam, with 56 samples. The values are relative to the range of the beam. They are clamped to
   0.5 m in each direction and scaled to the range -1 to 1. As a result, the width of a person in
   the window depends less on the distance.
3. **Network** (`dr_spaam_network.py`, `spatial_attention.py`). Convolutions find features in each
   cutout. The attention then compares each beam with the memory of the 17 nearest beams, itself
   included. This lets the network use earlier scans when a person moves across beams.
4. **Votes to persons** (`person_suppressor.py`). Each beam votes for a person centre with its
   offset. The best score wins, and all other votes within 0.5 m of it are dropped. This continues
   with the next best vote. Two people closer than about 0.5 m can give one detection between them.
5. **Limits** (`dr_spaam_detector.py`). A person needs a score of at least 0.9 and a distance of at
   most 10 m from the laser. Farther away, only one or two beams hit a leg.
6. **Wall filter** (`map_filtered_detector.py`). This step is off by default. See
   [Wall filter](#wall-filter).

The attention mixes the features $X_t$ of the scan with the memory $M_{t-1}$. $E$ is a learned
embedding with 128 values for each beam. The softmax of beam $i$ covers only the beams $j$ with
$|i - j| \le 8$:

$$
M_t = 0.5\ X_t + 0.5\ \mathrm{softmax}\left(E(X_t)\ E(M_{t-1})^T\right) M_{t-1}
$$

For the first scan of a search, $M_t = X_t$.

A beam at angle $\theta$ with range $r$ and offset $(d_x, d_y)$ votes for this centre in the laser
frame. $d_x$ is across the beam and $d_y$ is along it:

$$
\varphi = \mathrm{atan2}(d_x,\ r + d_y) \qquad
\rho = \frac{r + d_y}{\cos \varphi} \qquad
c = \left(\rho \cos(\theta + \varphi),\ \rho \sin(\theta + \varphi)\right)
$$

### 3. Tracking

Code: `tracking/stone_soup_tracker.py`

The tracker is a Kalman filter with a constant-velocity model. The state is
$x = (p_x, v_x, p_y, v_y)$ in metres and metres per second. Tracking starts at the first
detection of a proposal, with a speed of zero and a large speed uncertainty.

For a time step $\Delta t$, each axis uses this model, with $q = 1\ \mathrm{m^2/s^3}$:

$$
F = \begin{pmatrix} 1 & \Delta t \\ 0 & 1 \end{pmatrix} \qquad
Q = q \begin{pmatrix} \Delta t^3/3 & \Delta t^2/2 \\ \Delta t^2/2 & \Delta t \end{pmatrix} \qquad
x' = F x \qquad P' = F P F^T + Q
$$

The tracker compares each detected position $z$ with the prediction. $H$ selects the position from
the state, and $R$ is the measurement noise with a standard deviation of 0.05 m:

$$
S = H P' H^T + R \qquad d = \sqrt{(z - H x')^T S^{-1} (z - H x')}
$$

```mermaid
flowchart TD
    predict["Predict the state at the scan time"] --> gate["Matches: d below 3.035 and 0.5 m or nearer to the prediction"]
    gate --> second{"More than one match, or more than one person nearer than 0.8 m to the last matched position?"}
    second -- "yes" --> ambiguous["AMBIGUOUS"]
    second -- "no" --> match{"One match?"}
    match -- "yes" --> update["Kalman update: MEASURED"]
    match -- "no" --> tolerance{"Longer than the miss tolerance without a match?"}
    tolerance -- "no" --> keep["Use the prediction: PREDICTED"]
    tolerance -- "yes" --> lost["LOST, or a new search before the lock"]
```

* **Gate.** The limit 3.035 is the 99% gate for two dimensions. The area inside this gate grows with
  the time since the last match, because the prediction becomes less certain. The jump limit of
  0.5 m does not grow.
* **Second person.** After the lock, a second detected person closer than 0.8 m to the last matched
  position of the target ends the session with `AMBIGUOUS`. Furniture that the network reports as a
  person counts too. The distance is larger than the 0.5 m of the detector, so the rule can act
  before two people give one detection.
* **No match.** The tracker returns the prediction but does not change its estimate. Thus a
  prediction never becomes evidence for the next one.
* **Detector misses the person.** After the lock, the session looks for the legs in the scan itself
  (`service/leg_bridge.py`). It uses at most two groups of points, within 300 mm of the prediction
  and of a leg in the scan before. Points of the learned surroundings, and points within 200 mm of
  the static map, do not count. The legs keep the target `MEASURED` for at most 1 s after the last
  detection, then the normal misses start. They are not used if the detector finds a person within
  0.8 m. A chair leg looks like a leg, so after the person leaves, the target can stay on a chair
  for that 1 s. These limits are estimates.

The noise values are estimates for a walking person. They are not measured on the robot.

### 4. Proposal and lock

Code: `service/perception_session.py`

The search proposes a person when all of these conditions are true:

* The zone has only one person. Two people in the zone give no proposal.
* The person stays within 150 mm of the place where the proposal started.
* At least 3 scans match, and the first and the last match are at least 200 ms apart
  (the default).

A scan with no person in the zone is a miss. By default the session tolerates misses for at most
500 ms. If a second person comes into the zone, the person moves too far or the misses last too
long, the proposal starts again. The session keeps the learned background.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> ACQUIRING: acquire
    ACQUIRING --> AWAITING_CONFIRMATION: stable person
    AWAITING_CONFIRMATION --> ACQUIRING: proposal fails
    AWAITING_CONFIRMATION --> LOCKED: confirm a MEASURED proposal
    LOCKED --> LOST: misses too long
    LOCKED --> AMBIGUOUS: second person
    LOCKED --> STALE: no fresh scan
```

The diagram does not show these transitions:

* `acquire()` starts a new search from each state, and `cancel()` goes to `IDLE` from each state.
* `ACQUIRING` and `AWAITING_CONFIRMATION` also go to `STALE` when no fresh scan comes. In a
  [parked watch](#parked-watch) they go to `ACQUIRING` instead.
* An interrupted stream or an error in the detection or tracking goes to `LOST` from
  `ACQUIRING`, `AWAITING_CONFIRMATION` and `LOCKED`.

After `LOST`, `AMBIGUOUS` or `STALE`, only `acquire()` starts a new search. The session never
locks a person again without the operator.

## Session API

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
| `NUUOPS_PERCEPTION_WEIGHTS` | `captures/weights/ckpt_jrdb_ann_ft_dr_spaam_e20.pth` in the repository folder | Weights file of the network. Its checksum is fixed in the code. |
| `NUUOPS_PERCEPTION_HOST` | `127.0.0.1` | Listen address. |
| `NUUOPS_PERCEPTION_PORT` | `50051` | Listen port. |
| `NUUOPS_PERCEPTION_TLS_CERTIFICATE_FILE` | none | Server certificate chain (PEM). |
| `NUUOPS_PERCEPTION_TLS_PRIVATE_KEY_FILE` | none | Private key of the server (PEM). |
| `NUUOPS_PERCEPTION_TLS_CLIENT_CA_FILE` | none | CA that signs the client certificates (PEM). |
| `NUUOPS_PERCEPTION_CLIENT_ROBOTS` | none | Robots of each TLS client: `client=robot,robot;client=robot`. |

Set the three TLS files or none of them. With them the server uses mutual TLS, and a client is
the common name of its certificate. A client gets only the robots of its entry in
`NUUOPS_PERCEPTION_CLIENT_ROBOTS`, so with no entry each call is refused.

With no TLS files the server listens only on a loopback address and accepts each robot name.
Each process on the same computer can then use each robot.

The weights file is not in Git and not in the wheel. If it is absent, the server does not start,
and the error names the path. A Git worktree does not have the file, so set the variable there.

One robot has one call at a time, and all calls share one inference thread. The server is
meant for one robot at a time, because one scan can take most of a scan period. The client
must wait for the reply to a scan before it sends the next one. The server
learns the surroundings for 3 seconds after each `AcquireTarget`, so keep the zone empty for
that time. A watch can skip this, see below. A client that does not take a reply for 5 seconds
loses its robot, and its
call closes with `DEADLINE_EXCEEDED` when it reads again. A second server on the same port
does not start. The server is tested
with synthetic scans only.

### Track call

One call is one acquisition attempt or one [parked watch](#parked-watch) for one robot. The server sends one reply for each client
event. It can also end the call without a client event when a time limit is reached.

```mermaid
sequenceDiagram
    participant Client as Java backend
    participant Server as gRPC server
    participant Core as Inference thread

    Client->>Server: AcquireTarget
    Server->>Core: acquire
    Core-->>Server: ACQUIRING
    Server-->>Client: ACQUIRING

    loop Search, one scan at a time
        Client->>Server: ScanFrame
        Server->>Core: observe
        Core-->>Server: observation
        Server-->>Client: ACQUIRING or AWAITING_CONFIRMATION
    end

    Client->>Server: ConfirmTarget
    Server->>Core: confirm
    Core-->>Server: LOCKED
    Server-->>Client: LOCKED

    loop Follow, one scan at a time
        Client->>Server: ScanFrame
        Server->>Core: observe
        Core-->>Server: observation
        Server-->>Client: LOCKED with position and velocity
    end

    Server-->>Client: IDLE, LOST, AMBIGUOUS or STALE
    Note over Client,Server: The call ends. A new attempt needs a new call.
```

These time limits end a call:

| Limit | Time | Result |
| --- | --- | --- |
| From the start of the call to `AcquireTarget` | 2 s | `DEADLINE_EXCEEDED` |
| Age of the newest accepted scan (not in a watch before the lock) | `stale_timeout_ns`, 0.1 to 2 s | `STALE` |
| Wait for a new scan, in a watch before the lock | `stale_timeout_ns` | `STALE` |
| From the receipt of an event to the answer of the core, in a watch before the lock | 1.5 s | `STALE` |
| From `AcquireTarget` to the lock | 30 s | `IDLE` with `POLICY_EXPIRY_ACQUISITION` |
| From the first proposal of a candidate to its confirmation | 10 s | `IDLE` with `POLICY_EXPIRY_CONFIRMATION` |
| Full call, also while locked | 600 s | `IDLE` with `POLICY_EXPIRY_CALL_LIMIT` |

The acquisition and confirmation limits do not end a watch, and its call limit counts from the lock.

The client sets `stale_timeout_ns` and `miss_tolerance_ns` (0 to 2 s) in `AcquireTarget`. A scan
can have 2000 points at most. The optional `static_map` turns on the [wall filter](#wall-filter)
for that call. It can have 200000 points at most.

### Parked watch

`AcquireTarget` with `watch` starts a watch: the server searches while the robot is parked, with
no limit to lock. Without `watch`, a call must lock in 30 seconds as before.

* Each `ACQUIRING` reply has a `search_state`: the server learns, or sees nobody, one person who is
  not stable yet, or several persons.
* A candidate can be locked only after `RequestConfirmation`, and only for 10 seconds. The end of
  that time, or `WithdrawConfirmation`, does not end the watch.
* The limit of 600 seconds for a call counts from the lock.
* Before the lock, a slow detection does not end the watch. If a scan is older than
  `stale_timeout_ns` when its answer is ready, or the scans have a gap of that length, the
  server drops the candidate and searches on. It keeps the learned surroundings. A dropped
  candidate cannot be locked.
* Before the lock, the watch ends with `STALE` if the server waits `stale_timeout_ns` for a new
  scan, or if the core has no answer after 1.5 seconds. From the lock on, the age of the scan
  counts as in each call.
* The server keeps the last learned surroundings of each robot in memory, for 16 robots at
  most. The next watch uses them if `parked_place_id` is the same and the laser moved at most
  50 mm and turned at most 0.5 degrees. Otherwise it learns again. A restart of the server
  clears them.
* A larger move before the lock drops the candidate, and the watch learns again.
* The server also keeps, for 16 robots at most, the last measured position of the person whom a
  watch locked. The next watches of this robot do not learn or hide the scan points within 400 mm
  of it, so a person who stands still after a loss is found again. This holds at each place of
  the robot, because the robot usually stops at a new place after a loss. The next lock of a
  watch replaces the position, and a restart of the server clears it.

The two movement limits are estimates and are not measured on the LD-90. The server does not see
a change of the surroundings at the same place: an object that was moved after the learning can
be seen as a person, until the client sends a new `parked_place_id`.

An object within 400 mm of the kept position that looks like a person can be proposed after the
person left. A client that confirms without the operator can then follow this object. Check this
again before the use on the real LD-90. The object also counts as a person in the zone, so the
watch can see several persons and propose nobody.

Surroundings that were learned with a kept position do not include the objects near it. These
objects stay visible at that place after the next lock, until the server learns the surroundings
again.

A person who moved more than 400 mm from the kept position and then stands still during the
learning is still hidden. The 400 mm come from simulated scans: the leg points of a still person
were up to 264 mm from the kept position, and the rest is for a small move.

### Log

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

### Wall filter

The network can report a wall or a door frame as a person. If `AcquireTarget` has a
`static_map`, the server drops a person if fewer than 10% of the scan points within 350 mm of
it are more than 200 mm from a map point. A point counts only for the nearest person, so a leg near a real
person does not keep a false person on the wall beside them. The false person can still stay
if a leg is nearer to it, as in a long step, or if the detector misses the real person in
that scan. The map must be the one that the laser poses refer to. It is for that call only.
The server writes to the log of each call if the filter is on. Without a map nothing is dropped.

The filter also joins two detections of one person, because the second one would end the target
with `AMBIGUOUS`. Two detections become one person between the legs if each has only one leg of
its own, at most 200 mm wide, and both legs together are at most 450 mm wide. Points on the map
do not count as legs. Two persons this close together who each show only one leg also become one.
This did not happen in 1200 simulator scans of two computed persons with their centres 500 to
800 mm apart. The two widths are not measured on real persons. Without a map no detections are
joined.

Use the filter only with the simulator. It can also drop a real person near a wall. If that
is a second person close to the target, the session does not end with `AMBIGUOUS`. In a test
with simulator scans and a computed two-leg person, the filter kept 82% of the detections at
120 to 200 mm from a wall, 92% at 200 to 300 mm and all from 300 mm. With two computed
persons 500 to 650 mm apart at 150 to 400 mm from a wall, it kept 103 of 113 detections (96
scans at 4 places). A person at 150 to 200 mm can be dropped beside another person or beside a
false person, because the other one takes some of the points. A pose error of more than
about 100 mm lets false persons through again. Before use on a real robot, test it with
recordings of real people near walls.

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
