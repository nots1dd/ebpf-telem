# The Controller (and the CPU Governor)

The controller (`controller/`) is the acting half of the system. The daemon
decides *what state the machine is in*; the controller decides *what to do
about it*. It is plain Python (stdlib only) and sits next to the inference
path, never inside it: requests flow through its proxy, but all heavy work
happens in the `llama-server` processes it manages.

This document explains how it works, component by component, and then covers
the CPU governor in detail. For the state definitions see
[STATES_AND_PROFILES.md](STATES_AND_PROFILES.md); for the big picture see
[GUIDE.md](GUIDE.md).

## 1. Startup sequence

`python3 -m controller.controller --config config/ebpf-telem.toml` does, in
order:

1. Load the TOML config (`profiles.py`): pool profiles, ports, policy table.
2. Open the state byte read-only (`shm_reader.py`). A missing file reads as
   state 0 - the controller works fine with the daemon absent.
3. Spawn the **warm pool** (`pool.py`): one `llama-server` per profile,
   sequentially in config order (full -> reduced -> lowpower), each on its own
   port (8110/8111/8112). Sequential matters: under VRAM pressure the reduced
   member must win the allocation race, which a concurrent spawn cannot
   guarantee. Each member's PID is published to
   `/dev/shm/ebpf-telem-exclude-pids` at fork time (before it allocates VRAM)
   so the daemon never mistakes pool VRAM for foreign pressure. A member that
   crashes is marked dead and skipped - the controller carries on with the
   survivors.
4. Start the **proxy** (`proxy.py`) on `:8100` and point it at the profile
   for the current state.

Startup is done when the proxy answers `/health`. Total cost: ~15-20 s, once,
before serving begins. After that, no adaptation step ever spawns a server.

## 2. The main loop

Every `shm.poll_ms` (100 ms):

```
poll the telemetry tail (latest daemon JSONL sample, for per-core busy data)
read the state byte
if it changed and anti-churn allows (>= 2 s since last action):
    apply the action set for the new state
if still in CPU_CONTENTION and 3 s since last containment scan:
    re-run containment (catches hogs that arrived late)
check pool members for deaths; log any
```

Three properties are deliberate:

- **Idempotent**: re-reading the same state is a no-op. Actions only happen
  on transitions.
- **Anti-churn**: `min_action_interval_s = 2.0` caps how often the action set
  can change, on top of the daemon's own EMA/hysteresis/dwell filtering.
- **Fail-soft**: every component tolerates the others being absent or dead.
  Worst case the system behaves like a static server.

## 3. What "apply a state" means

`apply_state()` executes the action set in a fixed order (all instant):

1. **Admission limit** -> the proxy's gate (`admission:-1` = unlimited).
2. **Proxy re-point** -> forward requests to the pool member for this state.
   Because that member is already warm, this is a pointer swap, not a
   restart. In-flight requests on the old member finish untouched.
3. **Governor** (only for CPU_CONTENTION) -> pin the active server, contain
   hogs; on leaving the state, restore everything.

Each application logs one JSON record, e.g.:

```json
{"ts_ms": 1789502954516, "event": "state_change", "from": 1, "to": 2,
 "actions": ["admission:2", "proxy_repoint:reduced", "governor_restore"],
 "apply_ms": 0.2}
```

Note the `apply_ms`: re-pointing a warm pool member costs **0.2 ms**. This is
the core improvement over the v1 design, which restarted the server and paid
3-4 s of dead time per transition.

## 4. The proxy and admission control

`proxy.py` is a threaded HTTP reverse proxy. Two knobs move at runtime:

- **Target port** (`set_target`): which pool member receives requests.
- **Admission limit** (`set_admission`): how many inference requests may be
  in flight at once. Implemented as a condition-variable gate (a semaphore
  whose limit can shrink and grow). Excess requests queue; after 30 s waiting
  they get `503 + Retry-After`.

Only inference endpoints (`/completion`, `/v1/completions`,
`/v1/chat/completions`, `/embeddings`) are gated. Probes (`/health`,
`/props`, `/metrics`) bypass the gate - a liveness check must never queue
behind a 30-second generation. (This was a real bug found in benchmarking:
gated health checks convoyed behind inference and looked like outages.)

Why admission control at all: when a foreign process saturates the GPU,
batched concurrent requests waste work per token. Measured on the GTX 1650:
serializing to 1 in-flight request under an SM burner raised useful
throughput from 34.9 to 50.2 tok/s (+44%). The tradeoff - queued requests
wait, so tail latency rises - is documented in
[RESULTS.md](RESULTS.md).

## 5. The CPU governor

`governor.py` handles state 1 (CPU_CONTENTION) with two zero-cost OS levers.
Both are `sched_setaffinity` calls - they take microseconds and need no
privileges beyond same-user ownership.

### 5a. Pinning the server

`apply(pid)` picks the N least-loaded **physical** cores and pins the active
server to them:

- Physical cores come from sysfs HT topology
  (`/sys/devices/system/cpu/cpuN/topology/thread_siblings_list`), so the
  server gets whole cores, not scattered hyper-threads.
- "Least loaded" ranks cores by the mean of the daemon's per-CPU busy
  percentages (latest telemetry sample).

On this machine (i5-11300H, 4 cores / 8 threads) with `cpu_governor_cores = 3`,
the server gets 6 of 8 logical CPUs.

### 5b. Containing the hogs

Pinning alone is not enough: the scheduler can still land hog threads on the
reserved cores. So `contain()` finds whoever is causing the contention and
confines *them* to the leftover cores:

1. Scan `/proc` twice, 300 ms apart; compute per-process CPU % from
   `utime + stime` deltas.
2. Candidates: same-UID, non-kernel, not protected, using more than
   `contain_cpu_pct` (default 50%) of one CPU.
3. Restrict each candidate's affinity to the complement of the reserved
   cores. This is the unprivileged analog of a cgroup `cpu.max` clamp.

Protection rules (learned the hard way - an early version pinned the user's
desktop compositor and the agent harness itself):

- Never touch the protected set: pool members, the controller itself, PID 1,
  kernel threads.
- Never touch the controller's **ancestor chain** (the shell/terminal/agent
  that launched it).
- Track every `(pid, old_mask)` change; restore all of them on state exit
  **and on controller shutdown**, even if some processes already exited.
- Re-scan every `contain_rescan_s` (3 s) while the state persists, so hogs
  that arrive *after* the state entry are still caught (idempotent -
  already-contained PIDs are skipped).

### Why the governor exists (and its honest limits)

Host CPU contention is real on a shared machine: builds, browsers, batch
jobs. Without intervention, llama.cpp's prompt processing and kernel
submission threads starve, and tokens slow even though the GPU is idle-ish.
Affinity is the only lever that works unprivileged and instantly.

The measured limit, stated plainly: for a fully GPU-offloaded model the
bottleneck is the GPU, so CPU-side levers mostly restore parity rather than
beat it (see [RESULTS.md](RESULTS.md)). The governor is still worth having -
it prevents the worst-case starvation and costs nothing - but it is not the
headline win. The headline win is availability under VRAM pressure.

## 6. Failure behavior

| Event | Controller response |
|---|---|
| Daemon down / state byte missing | reads state 0, serves normally |
| Pool member dies at spawn | marked dead, others continue; state mapping that needs it logs `member_unavailable:<name>` and the proxy keeps its last good target |
| Pool member dies mid-run | detected via `poll()`, logged as `member_died`; exclude-pid file republished without it |
| `--dry-run` | computes and logs every action, executes nothing (no spawns, no affinity changes) |
| SIGINT/SIGTERM | restores all affinity changes, stops proxy, SIGTERM->SIGKILLs pool members, removes the exclude-pid file, exits 0 |

## 7. Tuning knobs (config/ebpf-telem.toml)

| Key | Default | Meaning |
|---|---|---|
| `shm.poll_ms` | 100 | state byte poll interval |
| `pool.startup_timeout_s` | 30 | per-member health wait at spawn |
| `pool.min_action_interval_s` | 2.0 | anti-churn: min seconds between action sets |
| `policy.cpu_governor_cores` | 3 | physical cores reserved for the server in state 1 |
| `policy.contain_enabled` | true | master switch for hog containment |
| `policy.contain_cpu_pct` | 50 | CPU% threshold for "is a hog" |
| `policy.contain_rescan_s` | 3.0 | late-hog rescan interval while in state 1 |

For profiles and the state table itself, see
[STATES_AND_PROFILES.md](STATES_AND_PROFILES.md).
