# Server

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
that time. A [watch](parked-watch.md) can skip this. A client that does not take a reply for 5 seconds
loses its robot, and its
call closes with `DEADLINE_EXCEEDED` when it reads again. A second server on the same port
does not start.

The automatic tests use synthetic scans only. The server also ran with scans from the real robot
in the lab. These runs do not verify the tracking.

See [Server log](server-log.md) for the messages of the server.

## Track call

One call is one acquisition attempt or one [parked watch](parked-watch.md) for one robot. The server sends one reply for each client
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
can have 2000 points at most. The optional `static_map` turns on the [wall filter](wall-filter.md)
for that call. It can have 200000 points at most.
