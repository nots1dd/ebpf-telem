# End-to-End Guide: How ebpf-telem Works

This guide walks through the whole system: what each piece does, how data
flows from hardware to a serving decision, and where to look when you want to
verify or debug something. Read it top to bottom; every claim maps to a real
file or command.

Related docs: [CONTROLLER.md](CONTROLLER.md) (controller + governor in
detail), [STATES_AND_PROFILES.md](STATES_AND_PROFILES.md) (state definitions,
profile parameters, reasoning), [ARCHITECTURE.md](ARCHITECTURE.md) (design
rationale), [INTERFACES.md](INTERFACES.md) (exact contracts),
[METHODOLOGY.md](METHODOLOGY.md) (benchmark protocol),
[RESULTS.md](RESULTS.md) (measured outcomes),
[CPU_CONTENTION_V2.md](CPU_CONTENTION_V2.md) (CPU state v2: attributed metrics and the CPU-inference result).

---

## 1. The 30-second version

A C daemon watches the machine (Linux CPU/runqueue state via eBPF/perf/proc,
GPU state via NVML) and condenses everything into **one number, 0-4**, written
to a single shared-memory byte at `/dev/shm/ebpf-telem-state`.

A Python controller polls that byte. Each number maps to a pre-decided
**action set**: which pre-warmed `llama-server` the proxy should forward to,
how many requests may be in flight, and which CPU cores the server gets.
Because every server profile is already running (the "warm pool"), adapting
to a new hardware state costs milliseconds - there is no restart on the hot
path.

```
   kernel/GPU hardware
        |  sampled
        v
   ebpf-telem-daemon (C)  ---->  /dev/shm/ebpf-telem-state  (1 byte: 0-4)
        |                             |
        +-> results/telemetry.jsonl   |  polled every 100 ms
                                      v
                              controller (Python)
                              | policy: state -> action set
              +---------------+----------------+----------------+
              v                                v                v
     admission proxy :8100          warm pool of         CPU governor
     (concurrency gate,        llama-server processes    (affinity pin +
      forwards to active        :8110 full               containment of
      pool member)              :8111 reduced            CPU hogs)
                                :8112 lowpower
```

## 2. Repository map

| Path | What it is |
|---|---|
| `ebpf/llc_probe.bpf.c` | CO-RE eBPF program: counts per-CPU context switches via the `sched/sched_switch` tracepoint |
| `daemon/src/` | the telemetry daemon (C) - sampling, filtering, state machine, shm writer |
| `daemon/tests/` | 31 C unit tests for the filter pipeline and state machine |
| `controller/` | the adaptive controller (Python, stdlib only) |
| `tests/` | 77 Python tests; run without a GPU via a stub server |
| `benchmarks/` | paired static-vs-adaptive benchmark harness + noise generators |
| `scripts/` | `setup.sh`, `run_daemon.sh`, `run_controller.sh`, `run_benchmarks.sh`, `demo.sh` (all have `-h`) |
| `config/ebpf-telem.toml` | controller config: profiles, pool ports, policy mapping |
| `docs/` | this guide plus architecture, contract, methodology, results |
| `results/` | benchmark JSON, per-run telemetry JSONL, per-process logs |

## 3. The daemon, piece by piece (`daemon/src/`)

The daemon answers one question every 50 ms: *what state is the machine in?*
It never touches the inference server directly.

| File | Responsibility |
|---|---|
| `main.c` | CLI parsing (`--shm-path`, `--telemetry-out`, `--simulate`, ...), the two-clock main loop, signal handling |
| `proc_cpu.c` | reads `/proc/stat`: runqueue length (`procs_running`), system busy %, per-CPU busy % - no privileges needed |
| `ebpf_cpu.c` | loads the BPF skeleton, reads per-CPU context-switch counts, computes switches/sec; needs `CAP_BPF` |
| `perf_llc.c` | `perf_event_open` on LLC misses/references -> LLC miss %; needs `CAP_PERFMON` |
| `nvml_gpu.c` | NVML: temperature, SM/mem clocks, throttle-reason bitmask, utilization, VRAM used/free, per-process VRAM (minus the exclusion list) |
| `pidfile.c` | re-reads `/dev/shm/ebpf-telem-exclude-pids` every cycle so the pool's own VRAM is not counted as foreign |
| `filter.c` | the signal conditioning: EMA -> hysteresis -> dwell timer (section 5) |
| `state.c` | the priority state machine: evaluates all conditions, picks the highest-priority active state |
| `shm.c` | writes the single state byte to `/dev/shm/ebpf-telem-state` |
| `telemetry.c` | appends one JSON line per 50 ms cycle to `results/telemetry.jsonl` (every raw + filtered metric) |
| `config.c` | optional flat `key = value` threshold overrides (defaults are compiled in) |
| `simulate.c` | `--simulate FILE` mode: replays scripted metric samples through the *same* filter+state-machine code - this is how the decision logic is tested without hardware |

### The main loop

Two clocks drive everything (defaults: CPU path 10 ms, GPU path 50 ms):

```
every 10 ms:  poll /proc/stat, BPF map, perf counters     -> cpu sample
every 50 ms:  poll NVML                                   -> gpu sample
              push all metrics through the filters
              evaluate the state machine
              if state changed: write the shm byte, log to stderr
              append a telemetry JSONL row
```

Missing capabilities degrade gracefully: without `CAP_BPF`/`CAP_PERFMON` the
daemon logs once, sets those metrics to `null` in the JSONL, and keeps making
decisions from runqueue/busy/NVML alone. This is the mode the shipped
benchmarks ran in; `sudo setcap cap_bpf,cap_perfmon+ep
daemon/ebpf-telem-daemon` (offered by `scripts/setup.sh`) lights up the rest.

## 4. The controller, piece by piece (`controller/`)

The controller answers: *given the state, what should the serving stack do?*

| File | Responsibility |
|---|---|
| `states.py` | the `HardwareState` enum (0-4) shared by all Python code |
| `shm_reader.py` | read-only mmap of the state byte; missing file -> state 0; never raises |
| `profiles.py` | loads the TOML config, renders each profile to a full `llama-server` argv |
| `pool.py` | the **warm pool**: spawns one server per profile (sequentially, in config order), waits for `/health`, publishes member PIDs to the exclude file **at fork time**, tracks deaths, tears everything down on exit |
| `proxy.py` | threaded HTTP reverse proxy on `:8100`; forwards to the active pool member; the admission gate limits concurrent *inference* requests per state (health checks bypass the gate) |
| `governor.py` | CPU actions: picks the least-loaded physical cores (HT-sibling aware) and pins the active server; contains runaway same-UID processes to the remaining cores; restores everything on exit |
| `policy.py` | pure function: state -> action plan (which profile, which admission limit, governor on/off), straight from the TOML `[policy]` table |
| `telemetry.py` | tails the daemon's JSONL so the governor sees per-core busy data |
| `exclude_pids.py` | atomic writer for `/dev/shm/ebpf-telem-exclude-pids` |
| `shm_writer.py` | CLI to write states by hand - used by tests and demos |
| `controller.py` | the main loop: start pool, start proxy, poll the byte every 100 ms, apply the action set on change, log a JSON record per transition |

Everything the controller does is **idempotent** (re-reading the same state
changes nothing) and **fail-soft** (dead pool member, missing daemon, missing
shm file - it logs and keeps going).

## 5. The signal path: raw metric to state byte

This is the part that keeps the system from flapping. Every metric flows
through the same three-stage pipeline (`daemon/src/filter.c`):

```
raw sample -> EMA -> hysteresis -> dwell timer -> confirmed condition
```

1. **EMA (alpha = 0.3)** smooths spikes. A one-cycle excursion barely moves
   the value; a sustained shift crosses it in ~3-5 samples.
2. **Hysteresis** uses separate enter/exit thresholds with a wide deadband
   (e.g. CPU contention enters at runq >= 12, exits at runq < 8). Hovering
   near a threshold cannot cause oscillation.
3. **Dwell timers** require the condition to hold for 3 consecutive cycles to
   enter and stay clear for 5 cycles to exit, so a single scheduler hiccup
   never causes a state change.

Then `state.c` applies the priority order - thermal > VRAM pressure > GPU
contention > CPU contention > healthy - so overlapping conditions resolve to
the most safety-critical one. Only the winning state's number is written to
the shm byte.

## 6. The five states

| # | State | Detection (daemon) | Action (controller) |
|---|---|---|---|
| 0 | HEALTHY | nothing else active | full profile, unlimited admission, no pinning |
| 1 | CPU_CONTENTION | runq >= 12 AND busy >= 90% (or LLC miss >= 35% with caps), sustained | pin active server to 3 least-loaded physical cores; contain CPU hogs to the remaining core |
| 2 | VRAM_PRESSURE | free VRAM < 900 MB or foreign VRAM > 1 GB | proxy re-points to the `reduced` member (partial CPU offload); admission 2 |
| 3 | GPU_COMPUTE_CONTENDED | util.gpu >= 90% sustained AND a *foreign* GPU process exists | admission 1 (serialize inference); same server |
| 4 | THERMAL_THROTTLED | NVML throttle bits, or temp >= 80 C, or SM clock < 60% of max under load | proxy re-points to the `lowpower` member (fewer GPU layers, smaller batches) |

Two details that took real debugging (see ARCHITECTURE.md "Amendments"):

- **Own-pool exclusion.** The daemon must not count the pool's own VRAM as
  foreign pressure, so the controller publishes member PIDs the instant each
  server is forked, before it allocates VRAM.
- **Own-load is not contention.** State 3 requires a foreign GPU process;
  otherwise our own generation (which legitimately pegs util.gpu at ~100%)
  would trigger it.

## 7. A request's journey

Steady state, state 0, client asks for 64 tokens:

1. Client POSTs `/completion` to the **proxy** at `:8100`.
2. The proxy checks the admission gate (unlimited in state 0 - no-op) and
   forwards to the active pool member, `full` at `:8110`.
3. `llama-server` generates; the response (including the `timings` block with
   `predicted_per_second`) flows back through the proxy unchanged.
4. Nothing else is involved. The daemon and controller are entirely off the
   request path - that is why measured overhead is under 1%.

Under state 3 (GPU contended), step 2's gate admits only one inference
request at a time; the rest queue at the proxy (503 + `Retry-After` after
30 s if it never clears). Health checks never touch the gate.

## 8. A state change's journey

Example: someone starts a memory-hungry GPU job while we serve.

1. **Sense.** NVML reports free VRAM sliding under 900 MB. The 50 ms cycle
   pushes `mem_free_mb` through its EMA.
2. **Confirm.** The EMA crosses the enter threshold and stays there 3 cycles
   (~150 ms). The state machine flips to `VRAM_PRESSURE`; `shm.c` writes `2`
   to the byte; a row lands in `telemetry.jsonl`.
3. **Decide.** The controller's next poll (within 100 ms) reads `2`, asks
   `policy.py` for the plan: profile `reduced`, admission 2, no governor.
4. **Act.** The proxy's target port flips 8110 -> 8111 (the reduced member is
   already warm - this is the whole point of the pool) and the admission
   limit becomes 2. Total apply time: ~0 ms. In-flight requests on the old
   member finish; new requests go to the reduced one.
5. **Log.** One JSON record: `{"event":"state_change","from":0,"to":2,
   "actions":["admission:2","proxy_repoint:reduced"],"apply_ms":...}`.
6. **Recover.** When the foreign job exits, the exit thresholds + dwell carry
   the state back to 0 and the proxy returns to the full member.

The state-1 path is similar but the action is `governor_pin` (server pinned
to the least-loaded cores) plus `governor_contain` (CPU hogs restricted to
the remaining cores). Both are `sched_setaffinity` calls - instant, and
restored when the state clears or the controller exits.

## 9. Failure and degradation behavior

| Situation | Behavior |
|---|---|
| Daemon not running / shm missing | controller reads state 0 (healthy); serving continues on the full profile |
| Daemon lacks `CAP_BPF`/`CAP_PERFMON` | eBPF/LLC metrics become `null`; runqueue/busy/NVML decisions continue |
| A pool member dies at spawn (e.g. VRAM shortage) | marked dead, logged as `member_unavailable:<name>`; controller continues with the survivors; proxy keeps serving the last good target |
| A pool member dies mid-run | detected via `poll()`; logged; proxy returns 502 for it rather than hanging |
| Controller exits (SIGINT/SIGTERM) | restores every affinity it touched, stops the proxy, tears down pool members (SIGTERM, then SIGKILL), removes the exclude-pid file |
| Noise tools | all print `READY`, honor `--duration`, and die cleanly on SIGTERM; the benchmark runner also kills stragglers and waits for VRAM/ports to free between reps |

## 10. Configuration

Two files, both optional (everything has defaults):

- **Daemon**: `ebpf-telem-daemon --config FILE`, flat `key = value`. All
  threshold keys (`cpu_runq_enter`, `vram_free_enter_mb`, `ema_alpha`,
  `enter_dwell_cycles`, ...) are listed with defaults in
  [INTERFACES.md](INTERFACES.md) section 4.
- **Controller**: `config/ebpf-telem.toml`. `[profiles.*]` define the pool
  members (port + raw llama-server args); `[policy]` maps states to profiles,
  admission limits, and governor behavior (`cpu_governor_cores`,
  `contain_enabled`, `contain_cpu_pct`).

Tune profiles first if you change the model or GPU; tune thresholds if you
see false transitions (they show up in the telemetry JSONL and the
controller's action log).

## 11. Running it

```bash
bash scripts/setup.sh          # build: eBPF probe, daemon, noise tools; checks llama-server + model
                               # (no NVIDIA host? the daemon builds a CPU-only variant:
                               #  make -C daemon NVML=0  - or let NVML=auto detect it)
sudo setcap cap_bpf,cap_perfmon+ep daemon/ebpf-telem-daemon   # optional: full eBPF/LLC metrics

bash scripts/demo.sh           # ~4-minute guided demo: each noise phase measures
                               # STATIC vs ADAPTIVE back-to-back and ends with a
                               # scoreboard verdict computed from the live numbers

# or by hand, three terminals:
bash scripts/run_daemon.sh                                  # telemetry daemon
bash scripts/run_controller.sh                              # controller + pool + proxy :8100
curl -s http://127.0.0.1:8100/completion -H 'Content-Type: application/json' \
     -d '{"prompt":"Hello","n_predict":32}'
```

## 12. Verifying it

- **Unit**: `make -C daemon test` (31 tests: EMA, hysteresis, dwell, state
  machine, pidfile) and `python3 -m unittest discover -s tests` (77 tests:
  shm, profiles, policy, governor, proxy, controller end-to-end with stub
  servers, daemon simulate integration). No GPU required.
- **Behavioral**: `bash scripts/run_benchmarks.sh --all --quick` (~12 min) or
  `--full` (~75 min). Six scenarios, each a paired static-vs-adaptive
  comparison with interleaved arms, bootstrap CIs, and Wilcoxon p-values;
  JSON + summary land in `results/`. See [METHODOLOGY.md](METHODOLOGY.md) for
  why it is built this way and [RESULTS.md](RESULTS.md) for what we got.

## 13. Where to look when something is wrong

| Symptom | Look at |
|---|---|
| "What state is it in and why?" | `tail results/telemetry.jsonl` - every raw and filtered metric plus the state, 20 rows/second |
| "Did the controller act?" | its stdout / `--log-file`: one `state_change` JSON record per transition, with `apply_ms` |
| "Is the daemon seeing my GPU process?" | the `gpu.other_proc_mem_mb` / `gpu.other_proc_count` fields; remember the pool's own PIDs are excluded via `/dev/shm/ebpf-telem-exclude-pids` |
| "Benchmark behaved oddly" | `results/proc_<name>_rep<i>_<ts>.log` captures every spawned process's output per rep |
| "States flap or never fire" | thresholds in the daemon config; verify the metric path is live (nulls in JSONL mean a capability is missing - run the setcap) |
