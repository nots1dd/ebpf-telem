# States and Profiles

This document defines the five hardware states, the four server profiles
they map to (as shipped; the set is config-driven), and the reasoning behind
every parameter. The machine-readable versions live in `daemon/src/config.c`
(thresholds) and `config/ebpf-telem.toml` (profiles and policy).

All thresholds are tunable: daemon via `--config FILE` (flat `key = value`),
controller via the TOML. Nothing here is sacred - the values below are the
ones validated on the GTX 1650.

## 1. The five states

The daemon evaluates all conditions every 50 ms and publishes the
highest-priority active one. Priority order (highest first): **4 > 2 > 3 > 1
> 0** - thermal safety beats availability, availability beats throughput.

### 0 - HEALTHY (default)

Everything nominal. No action beyond serving from the `full` profile with
unlimited admission.

### 1 - CPU_CONTENTION

| | |
|---|---|
| Gate | the pool is actually doing CPU work: watched-pid CPU >= 150% of one core, sustained 500 ms (exits below 75%). GPU-bound decode stays under ~100% with sub-500 ms prompt bursts, so the state **only fires when inference is running on the CPU** |
| Injury (any) | watched per-thread runqueue latency >= 5 ms (eBPF); watched per-PID LLC miss >= 35% (perf, unprivileged); system runq >= 12 AND busy >= 90%; foreign CPU hog present (`foreign_hog_count >= 1`) |
| Exit | gate closes OR all injuries clear, sustained 5 cycles |
| Signals | per-pid /proc CPU, per-pid perf LLC, eBPF runqueue latency, /proc hog scan - all attributed to the pool PIDs from the exclusion file |
| Action | governor: pin all server threads to 3 least-loaded physical cores, contain all hog threads to the rest; profile per config; admission unlimited |

Reasoning: only acted on when our own server is both CPU-busy and starved.
Measured result with CPU inference (`-ngl 0`) under an 8-thread spin hog:
4.8 -> 26.7 tok/s (+456%). Full analysis, metric rationale, and the bugs
found on the way (per-thread affinity, jiffy quantization, remediation
feedback loop): [CPU_CONTENTION_V2.md](CPU_CONTENTION_V2.md).
`cpu_require_server_busy = 0` in the daemon config restores the old
gateless behavior.

### 2 - VRAM_PRESSURE

| | |
|---|---|
| Enter | free VRAM < 900 MB, **or** foreign processes hold > 1024 MB, sustained 3 cycles (150 ms) |
| Exit | free VRAM > 1500 MB and foreign VRAM < 256 MB, sustained 5 cycles |
| Signals | NVML memory info + per-process VRAM (minus the pool's own PIDs) |
| Action | proxy re-points to the `reduced` profile; admission 2 |

Reasoning: on a 4 GB card, VRAM is the resource that fails **hard** - a
full-offload server that cannot allocate does not get slow, it dies. The
900 MB enter threshold is the full profile's footprint (~635 MB) plus margin:
below it, the full profile could not (re)start. The reduced profile needs
only ~335 MB, so it still fits. This state is the system's headline result:
static availability 0.0 vs adaptive 1.0 (see [RESULTS.md](RESULTS.md)).

### 3 - GPU_COMPUTE_CONTENDED

| | |
|---|---|
| Enter | util_gpu_ema >= 90% sustained 3 cycles **and** at least one foreign GPU process exists |
| Exit | util < 60% (or the foreign process leaves), sustained 5 cycles |
| Signals | NVML utilization + process list |
| Action | admission 1 (serialize inference); profile stays `full` |

Reasoning: two compute workloads time-slicing one SM array waste work per
token; measured +44% useful throughput from serializing our side. The
foreign-process requirement matters: our own generation legitimately pegs
util.gpu at ~100%, and without it the state would fire on every request
(this was a real bug found in bring-up). The tradeoff - queued requests wait,
so P99 rises - is accepted and documented.

### 4 - THERMAL_THROTTLED

| | |
|---|---|
| Enter | NVML throttle-reason bits (SW/HW thermal) set, **or** temp >= 80 C, **or** SM clock < 60% of max while util > 50% - any, sustained 3 cycles |
| Exit | condition clear 5 cycles and temp < 70 C |
| Signals | NVML throttle reasons, temperature, clocks |
| Action | proxy re-points to the `lowpower` profile; admission 2 |

Reasoning: when the GPU is thermally limited, the only useful move is to cut
its work and let clocks recover. Three redundant triggers because hardware
reporting varies: some cards expose throttle bits, some only show the
symptom (clock droop under load). On this desktop GTX 1650 the cooler never
lets the card near 83 C, so the state is exercised via `--simulate` and unit
tests rather than live; on a fanless/laptop Turing it is the path that
prevents thermal shutdown.

## 2. The profiles

Profiles are pre-spawned `llama-server` processes. Only startup knobs exist
in llama.cpp, which is exactly why the pool exists: the knobs that matter are
baked in before traffic arrives. The shipped set is full / full_cpu_dim /
reduced / lowpower; the first and last two are the structural ones,
full_cpu_dim is a shipped experiment (see its entry).

### `full` (port 8110) - states 0, 3

```
-ngl 999 -fa on -c 2048 -t 4 -b 512 -ub 512
```

| Flag | Value | Why |
|---|---|---|
| `-ngl 999` | all 24 layers on GPU | the 0.5B Q8 model fits in ~635 MB; GPU decode is ~3.5x CPU decode here |
| `-fa on` | flash attention | less KV memory traffic; free on Turing |
| `-c 2048` | context | enough for the workload; every extra GB of KV is VRAM the pressure states need |
| `-t 4` | 4 threads = 4 physical cores | more threads on 4C/8T just add contention |
| `-b/-ub 512` | batch | llama.cpp defaults; generation is decode-bound so batching changes little |

### `reduced` (port 8111) - state 2

```
-ngl 8 -fa on -c 1024 -t 4 -b 256 -ub 256
```

| Flag | Value | Why |
|---|---|---|
| `-ngl 8` | 8 of 24 layers on GPU | ~1/3 of weights on GPU -> ~335 MB total footprint, fits in the < 900 MB gap the state is defined by |
| `-c 1024` | halved context | KV cache VRAM scales with context; shrinking it is what makes the member small enough to spawn under pressure |
| `-b/-ub 256` | smaller batches | less transient VRAM and less DRAM bandwidth demand |

Cost: ~31-42 tok/s instead of ~155. That is the price of serving at all when
a co-tenant holds 3.2 GB of the card.

### `lowpower` (port 8112) - state 4

```
-ngl 4 -fa on -c 1024 -t 2 -b 128 -ub 128
```

| Flag | Value | Why |
|---|---|---|
| `-ngl 4` | 4 of 24 layers on GPU | minimal GPU work per token -> minimal power draw while the card is throttling |
| `-t 2` | 2 threads | CPU does most of the compute now; 2 threads also cap host power |
| `-b/-ub 128` | small batches | small GPU dispatches, low energy per step |

### `full_cpu_dim` (port 8113) - state 1 (as shipped)

```
-ngl 999 -fa on -c 1024 -t 4 -b 512 -ub 512
```

Same full GPU offload as `full` with a halved context: identical decode
speed, smaller host-side footprint (KV + buffers) while the CPU is under
pressure. Safe experiment: with the gate, state 1 never fires during normal
GPU-bound serving anyway. Swap the mapping back to `full` in
`[policy].state_profile` to disable it.

## 3. The mapping (policy table)

From `config/ebpf-telem.toml`:

| State | Profile | Admission | Governor |
|---|---|---|---|
| 0 HEALTHY | full | unlimited | off |
| 1 CPU_CONTENTION | full_cpu_dim | unlimited | pin + contain (all threads) |
| 2 VRAM_PRESSURE | reduced | 2 | off |
| 3 GPU_COMPUTE_CONTENDED | full | 1 | off |
| 4 THERMAL_THROTTLED | lowpower | 2 | off |

The pattern: profile switches only happen where a server configuration can
actually change the outcome. VRAM pressure and thermal are GPU-rooted, so
they switch profiles. GPU SM contention gets admission control. CPU
contention gets scheduler levers; the shipped config additionally maps it to
`full_cpu_dim` (same full GPU offload, halved context) as an experiment in
trimming host-side footprint - the gate means this only ever activates while
the server is genuinely CPU-busy.
The design rule: do not restart servers for problems the server cannot
influence.

## 4. Tuning guide

- **Adding a profile**: add a `[profiles.<name>]` table (port + args) and map
  a state to it in `[policy].state_profile`. The pool spawns it, the demo
  lists it, and the proxy can target it - no other code changes. Mind the
  VRAM budget: every pool member is resident, so total pool VRAM must leave
  room for the pressure profile to matter.
- **Different model size**: update the profiles' `-ngl`/`-c` so `reduced`
  still fits the enter threshold's gap, and re-derive `vram_free_enter_mb` as
  (full profile footprint + ~250 MB margin).
- **Bigger host CPU**: scale `cpu_runq_enter`/`cpu_runq_exit` with logical
  CPUs (~1.5x / ~1x core count), `cpu_watch_busy_enter_pct` with the server's
  thread count (`-t` x 100% is the CPU-inference ceiling), and
  `cpu_governor_cores` to keep at least one physical core for the rest of
  the system.
- **False transitions**: raise `enter_dwell_cycles` or widen the hysteresis
  gap before touching thresholds - noise rejection is the dwell timer's job.
- **False thermal trips on weird drivers**: drop the clock-fraction trigger
  (`thermal_clock_frac = 0`) and rely on throttle bits + temperature.
