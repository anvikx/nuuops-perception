# How it works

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
        legBridge["If nobody is near the target, look for its legs, for at most 1 s"]
        associate{"Match to the target"}
        detectFollow --> legBridge --> associate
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

## 1. Background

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
[Parked watch](parked-watch.md).

## 2. Person detection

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
   [Wall filter](wall-filter.md).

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

## 3. Tracking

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
    predict["Predict the state at the scan time"] --> legs["After the lock: add the legs if the detector found nobody near the target"]
    legs --> gate["Matches: d below 3.035 and 0.5 m or nearer to the prediction"]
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

## 4. Proposal and lock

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
  [parked watch](parked-watch.md) they go to `ACQUIRING` instead.
* An interrupted stream or an error in the detection or tracking goes to `LOST` from
  `ACQUIRING`, `AWAITING_CONFIRMATION` and `LOCKED`.

After `LOST`, `AMBIGUOUS` or `STALE`, only `acquire()` starts a new search. The session never
locks a person again without the operator.
