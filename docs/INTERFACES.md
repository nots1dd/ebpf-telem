# Interfaces Contract

Single source of truth for cross-component contracts. Every component (daemon,
controller, benchmarks, tests) MUST code against this file. If a change is
needed, change this file first.

## 1. System states

```
0 HEALTHY                 all metrics nominal
1 CPU_CONTENTION          the inference server is CPU-active AND measurably starved:
                          gate (watched pool CPU% >= 150% SUSTAINED 500 ms - GPU
                          prompt bursts are shorter and must not trip it) AND injury
                          (watched runqueue latency / watched LLC misses high, legacy
                          runq+busy, or at least one foreign CPU hog). The hog signal
                          is remediation-independent: a contained hog is still hungry,
                          so state 1 does not flap when containment works.
                          With no watched pool registered, the gate passes (legacy).
2 VRAM_PRESSURE           other processes hold VRAM; free VRAM below what the full profile needs
3 GPU_COMPUTE_CONTENDED   GPU SMs saturated by other compute work
4 THERMAL_THROTTLED       NVML throttle reasons active, or temp/clock evidence of thermal limit
```

Priority when several are active (highest first): 4, 2, 3, 1, 0.

Names as strings (for logs/JSON): `HEALTHY`, `CPU_CONTENTION`, `VRAM_PRESSURE`,
`GPU_COMPUTE_CONTENDED`, `THERMAL_THROTTLED`.

## 2. Shared memory state byte

- Path: `/dev/shm/ebpf-telem-state` (daemon flag `--shm-path`).
- Exactly 1 byte, values 0-4 from section 1.
- Daemon: `open(O_CREAT|O_RDWR, 0644)`, `ftruncate(1)`, `mmap(PROT_READ|PROT_WRITE, MAP_SHARED)`.
  Writes with a single-byte store (atomic on x86). Initial value 0.
- Readers: `open(O_RDONLY)`, `mmap(PROT_READ, MAP_SHARED)`. Poll interval is the
  reader's choice (controller default 100 ms).
- Readers MUST treat missing/unreadable file as state 0 and MUST tolerate the
  daemon being absent.

## 3. Telemetry stream (JSONL)

Daemon flag `--telemetry-out PATH` (default `results/telemetry.jsonl`). One JSON
object per NVML poll cycle (default 50 ms). Schema (all fields always present;
use `null` when a metric is unavailable, e.g. no CAP_PERFMON):

```json
{
  "ts_ms": 1726400000000,
  "state": 0,
  "cpu": {
    "runq": 2,                 // /proc/stat procs_running
    "busy_pct": 34.1,          // system-wide CPU busy, 100*busy/total jiffies delta
    "ctx_switches_per_s": 8123, // eBPF sched_switch rate (null if BPF unavailable)
    "per_cpu_busy_pct": [10.0, 12.1, ...],   // one entry per logical CPU, from /proc/stat
    "llc_miss_pct": 12.3,      // perf LLC misses/references (null if not permitted)
    "runq_lat_ms": 0.42,       // eBPF: avg wakeup->scheduled latency, all tasks
                               // (null if BPF unavailable)
    "watched_runq_lat_ms": 0.31, // same, pool-member pids only (null if BPF
                               // unavailable or no watched pids registered)
    "watched_cpu_pct": 96.2,   // watched pool CPU, percent of ONE core
                               // (/proc/<pid>/stat utime+stime deltas; null if
                               // no watched pids registered)
    "watched_llc_miss_pct": 8.1, // per-pid perf LLC misses/refs, watched pids
                               // (null if perf denied or no watched pids)
    "foreign_hog_count": 1     // non-pool processes using > 50% of a core
                               // (/proc scan every ~300 ms; always present)
  },
  "gpu": {
    "temp_c": 41,
    "sm_clock_mhz": 1785,
    "sm_clock_max_mhz": 1785,
    "mem_clock_mhz": 6001,
    "util_gpu_pct": 12,
    "util_mem_pct": 3,
    "mem_used_mb": 635,
    "mem_free_mb": 3461,
    "other_proc_mem_mb": 0,    // VRAM held by processes that are NOT our pool members
    "other_proc_count": 0,     // number of those foreign GPU processes (drives
                               // the state-3 gate, see §3a amendment A2)
    "throttle_reasons": "0x0", // hex string of nvmlClocksEventReasons bitmask
    "thermal_active": false,   // any SW/HW thermal slowdown bit
    "power_w": null            // null when GPU does not report power (GTX 1650)
  },
  "filtered": {                // post-pipeline values used for decisions
    "runq_ema": 2.1,
    "llc_miss_ema": 12.0,
    "util_gpu_ema": 10.2,
    "mem_free_ema_mb": 3460.0,
    "temp_ema": 41.0
  }
}
```

## 3a. PID exclusion file (own-pool VRAM accounting)

`other_proc_mem_mb` must NOT count the controller's own pool members, or the
daemon will permanently see VRAM_PRESSURE once the warm pool is up.

- Path: `/dev/shm/ebpf-telem-exclude-pids` (daemon flag `--exclude-pid-file`,
  default that path; controller flag `--exclude-pid-file` same default).
- Content: newline-separated decimal PIDs of processes whose VRAM belongs to
  "us" (the pool members). Written by the controller whenever the pool set
  changes (write temp file + rename for atomicity).
- Daemon re-reads the file every NVML cycle; missing/malformed file = empty
  set (count everything). `other_proc_mem_mb` = total VRAM of GPU processes
  whose PID is not in the set. Stale PIDs (process exited) are naturally
  ignored since NVML only reports live processes.
- The controller MUST publish each pool member's PID at fork time (immediately
  after `Popen`, before the member has loaded the model and grabbed VRAM), not
  after health checks. Otherwise the daemon sees unregistered VRAM during pool
  spawn and enters VRAM_PRESSURE spuriously.
- The same set also feeds the BPF watched-pid map (`watched` in
  `ebpf/llc_probe.bpf.c`): pool-member runqueue latency
  (`watched_runq_lat_ms`) is attributed separately for the CPU_CONTENTION
  latency trigger. The daemon syncs the map whenever the file content changes.

Amendment A2 (state 3 requires a foreign GPU process): `GPU_COMPUTE_CONTENDED`
enters only when `util_gpu_ema >= gpu_util_enter_pct` AND at least one GPU
process outside the exclusion set is present (`other_proc_mem_mb > 0` or a
foreign PID in the NVML process list). Our own inference load driving util to
100% is healthy load, not contention. Config key: `gpu_contend_requires_other = 1`
(1 = require foreign process, 0 = util alone; default 1).

Amendment A3 (VRAM pressure scenario sizing): on the 4096 MiB GTX 1650 the
noise grab is 3500 MB, so free VRAM (~590 MB) is below what the full profile
needs (~635 MB) but enough for the reduced member (~250 MB).

## 4. Daemon CLI

```
ebpf-telem-daemon [options]
  --shm-path PATH         state byte path (default /dev/shm/ebpf-telem-state)
  --telemetry-out PATH    JSONL telemetry log (default results/telemetry.jsonl)
  --cpu-interval-ms N     CPU/eBPF poll interval (default 10)
  --nvml-interval-ms N    NVML poll interval (default 50)
  --config FILE           key=value thresholds file (optional; defaults compiled in)
  --no-ebpf               skip BPF load even if permitted (degraded: /proc only)
  --simulate FILE         read metric samples from FILE instead of hardware
  --exclude-pid-file PATH own-pool PID file, re-read every NVML cycle
                          (default /dev/shm/ebpf-telem-exclude-pids; see §3a)
  --once                  single sample then exit (smoke test)
  --verbose               debug logging to stderr
  -h, --help              usage
```

Exit codes: 0 clean shutdown (SIGINT/SIGTERM), 1 arg/usage error, 3 unexpected
internal error. (2 was "NVML init failure" - retired: NVML is optional; on
init failure or in the NO_NVML build the daemon logs once and continues with
all gpu metrics null.)

### Daemon build variants (NVML)

`make -C daemon` takes an NVML knob for hosts without an NVIDIA GPU:

- `NVML=auto` (default): NVML is compiled in when nvml.h (searched:
  `$NVML_INC`, `/opt/cuda/targets/x86_64-linux/include`,
  `/usr/local/cuda/include`, `/usr/include`) AND `libnvidia-ml.so`
  (`$NVML_LIB`, `/usr/lib`, `/usr/lib/x86_64-linux-gnu`, `/usr/lib64`) are
  both present; otherwise the no-NVML variant is built.
- `NVML=1`: require NVML; the build fails with a clear message if not found.
- `NVML=0`: force the no-NVML build (`-DNO_NVML`, no `-lnvidia-ml`).

The chosen variant is printed during the build. In the no-NVML variant the
daemon runs CPU-only: init succeeds, every gpu metric is null (schema
intact), states 2/3/4 never fire, and CPU-inference decisions (state 1)
work unchanged. Verify with:
`make -C daemon clean && make -C daemon NVML=0 && make -C daemon test`.

### Simulate file format

Plain text, one sample per line, `key=value` pairs separated by spaces. Keys:
`runq busy_pct llc_miss_pct temp_c sm_clock_mhz util_gpu_pct mem_used_mb
other_proc_mem_mb other_proc_count throttle_reasons runq_lat_ms
watched_runq_lat_ms watched_cpu_pct watched_llc_miss_pct foreign_hog_count
sleep_ms`.
`sleep_ms` controls pacing.
Unspecified keys keep their previous value. `#` starts a comment. The simulator
feeds these through the SAME filter + state-machine code path as real metrics.
`llc_miss_pct`, `runq_lat_ms`, `watched_runq_lat_ms`, `watched_cpu_pct` and
`watched_llc_miss_pct` report as unavailable (null) until their key appears at
least once; `foreign_hog_count` is always available and defaults to 0;
omitting `watched_cpu_pct` exercises the empty-watch-set gate
bypass, omitting `watched_runq_lat_ms`/`watched_llc_miss_pct` exercises the
system-metric fallbacks.

Example:
```
# heat the GPU
temp_c=85 throttle_reasons=0x20 sleep_ms=200
temp_c=86 throttle_reasons=0x20 sleep_ms=200
temp_c=60 throttle_reasons=0x0 sleep_ms=1000
```

### Threshold config file (`--config`)

Flat `key = value`, `#` comments. Keys (defaults shown):

```
# CPU_CONTENTION (state 1) = GATE AND INJURY (cpu_require_server_busy=1).
# Gate: watched pool CPU% EMA >= cpu_watch_busy_enter_pct sustained for
# cpu_watch_enter_dwell_cycles CONSECUTIVE NVML cycles (default 10 x 50 ms =
# 500 ms; GPU-inference prompt bursts spike ~220% for < 500 ms, CPU-inference
# decode sustains 200-400% for seconds - the dwell separates them). The gate
# counter resets when the level drops below enter. Gate closes when the EMA
# drops below cpu_watch_busy_exit_pct for exit_dwell_cycles cycles.
# Injury (any): watched runqueue latency EMA >=
# cpu_runq_lat_enter_ms, OR watched LLC miss EMA >= llc_miss_enter_pct, OR the
# legacy system path (runq_ema >= cpu_runq_enter AND busy_ema >=
# cpu_busy_enter_pct), OR foreign_hog_count >= 1 (raw presence signal, no EMA;
# exits at 0; remediation-independent: a contained hog is still at 100% of its
# allotted core). Watched metrics fall back to system-wide values when
# unavailable. Empty watched set -> gate passes (legacy standalone behavior).
# cpu_require_server_busy = 0 restores the pre-gate behavior exactly.
# Exit: gate below exit threshold OR all injury paths cleared (dwell-timed).
cpu_require_server_busy = 1
cpu_watch_busy_enter_pct = 150.0
cpu_watch_busy_exit_pct = 75.0
cpu_watch_enter_dwell_cycles = 10
cpu_runq_enter = 12
cpu_runq_exit = 8
cpu_busy_enter_pct = 90.0
cpu_busy_exit_pct = 70.0
llc_miss_enter_pct = 35.0
llc_miss_exit_pct = 15.0
cpu_runq_lat_enter_ms = 5.0
cpu_runq_lat_exit_ms = 2.0
# VRAM_PRESSURE (state 2)
vram_free_enter_mb = 900
vram_free_exit_mb = 1500
vram_other_enter_mb = 1024
vram_other_exit_mb = 256
# GPU_COMPUTE_CONTENDED (state 3)
gpu_util_enter_pct = 90.0
gpu_util_exit_pct = 60.0
gpu_contend_requires_other = 1   # 1 = also require a foreign GPU process (§3a A2)
# THERMAL_THROTTLED (state 4)
thermal_temp_enter_c = 80
thermal_temp_exit_c = 70
thermal_clock_frac = 0.6     # sm_clock < frac * max while util > 50% => thermal evidence
# filter pipeline
ema_alpha = 0.3
enter_dwell_cycles = 3
exit_dwell_cycles = 5
```

## 5. Controller (Python package `controller/`)

Stdlib only, Python >= 3.11. Entry point:

```
python3 -m controller.controller --config config/ebpf-telem.toml [options]
  --config PATH     TOML config (profiles, pool, policy)   [required]
  --shm-path PATH   override state byte path
  --dry-run         decide and log actions but do not execute (no spawns, no os actions)
  --once            one poll cycle then exit
  -v, --verbose
```

Simulation writer (tests, demos without daemon):

```
python3 -m controller.shm_writer --shm-path PATH --state N        # write once
python3 -m controller.shm_writer --shm-path PATH --script FILE    # replay "STATE SLEEP_MS" lines
```

### Config TOML (`config/ebpf-telem.toml`)

```toml
[shm]
path = "/dev/shm/ebpf-telem-state"
poll_ms = 100

[server]
binary = "llama.cpp/build/bin/llama-server"
model = "qwen2.5-0.5b-instruct-q8_0.gguf"

[proxy]
listen_port = 8100
enabled = true

[pool]
startup_timeout_s = 30
min_action_interval_s = 2.0     # controller-side anti-churn

[profiles.full]                 # states 0,1,3
port = 8110
args = ["-ngl", "999", "-fa", "on", "-c", "2048", "-t", "4", "-b", "512", "-ub", "512"]

[profiles.reduced]              # state 2 (VRAM pressure)
port = 8111
args = ["-ngl", "8", "-fa", "on", "-c", "1024", "-t", "4", "-b", "256", "-ub", "256"]

[profiles.lowpower]             # state 4 (thermal)
port = 8112
args = ["-ngl", "4", "-fa", "on", "-c", "1024", "-t", "2", "-b", "128", "-ub", "128"]

[policy]
state_profile = { HEALTHY = "full", CPU_CONTENTION = "full",
                  VRAM_PRESSURE = "reduced", GPU_COMPUTE_CONTENDED = "full",
                  THERMAL_THROTTLED = "lowpower" }
# max in-flight requests at the proxy per state (-1 = unlimited)
admission = { HEALTHY = -1, CPU_CONTENTION = -1, VRAM_PRESSURE = 2,
              GPU_COMPUTE_CONTENDED = 1, THERMAL_THROTTLED = 2 }
# CPU governor (state 1): pin server to least-loaded physical cores
cpu_governor_enabled = true
cpu_governor_cores = 2          # how many physical cores to reserve for the server
```

### Controller behavior

- On startup: spawn ALL pool members concurrently, wait for `/health` on each
  (or log + mark member dead; controller keeps running). Re-point proxy to the
  member for the current state.
- On state change: apply the action set for the new state, in order:
  1. proxy admission limit update (instant)
  2. proxy re-point to target pool member (instant)
  3. CPU governor (state 1): compute per-core busy from the daemon telemetry
     JSONL (`per_cpu_busy_pct` last sample), pick the `cpu_governor_cores`
     least-loaded physical cores (respect HT siblings from
     `/sys/devices/system/cpu/cpuN/topology/thread_siblings_list`), pin the
     active server PID via `os.sched_setaffinity`. Additionally CONTAIN the
     contenders: same-UID, non-protected processes whose recent CPU use
     exceeds `contain_cpu_pct` (default 50% of one CPU, measured over a ~300 ms
     /proc/<pid>/stat window) get their affinity restricted to the complement
     of the reserved cores (unprivileged analog of cgroup cpu.max; with root
     one would use cgroups instead). Protected set: pool members, the daemon,
     the controller itself, PID 1, and kernel threads. On leaving state 1,
     restore full affinity mask on every process the governor touched (it must
     track what it changed). Never touch a process more than once per state
     entry unless its affinity was externally reset.
  4. log a JSON action record to stdout (and `--log-file` if given):
     `{"ts_ms":..,"event":"state_change","from":0,"to":2,"actions":["proxy_repoint:reduced","admission:2"],"apply_ms":3.1}`
- Every mutation MUST be idempotent (same state re-read = no-op).
- `--dry-run` logs what it WOULD do, executes nothing.

## 6. llama-server facts (measured on this machine, GTX 1650)

- Cold start to `/health` OK: ~2.1 s. VRAM with `-ngl 999 -c 2048`: ~635 MiB.
- This llama.cpp build requires ENUM flash-attn: `-fa on` (NOT bare `--flash-attn`).
- Completion endpoint: `POST /completion {"prompt": str, "n_predict": int, "temperature": 0}`
  returns JSON with `content` and `timings` (`predicted_per_second`,
  `prompt_per_second`, `predicted_ms`, ...).
- Health: `GET /health` -> 200.
- Generation: ~155 tok/s, prompt: ~260 tok/s (single stream, n_predict 64).

## 7. Benchmarks (`benchmarks/`), stdlib Python except gpu_burn (torch venv)

```
python3 -m benchmarks.runner --scenario NAME [options]
  --scenario NAME     baseline_overhead | cpu_contention | vram_pressure |
                      gpu_contention | thermal | mixed
  --reps N            paired repetitions (default 4)
  --duration S        seconds per measurement arm (default 30)
  --n-predict N       tokens per request (default 64)
  --concurrency N     client concurrency (default 1; gpu_contention default 4)
  --output PATH       results JSON (default results/<scenario>_<ts>.json)
  --static-args STR   extra llama-server args for the static arm
  --list              list scenarios and exit
```

Paired interleaved protocol (mandatory): within one rep, the STATIC arm and the
ADAPTIVE arm run back-to-back under identical noise; rep order alternates
(S,A,S,A,...) to cancel thermal/page-cache drift. Output JSON: per-rep samples
(latencies ms, tok/s, availability), plus `stats.py` summary: per-arm
mean/P50/P95/P99, paired delta with bootstrap 95% CI (10k resamples, stdlib
`random`), Wilcoxon signed-rank p (normal approximation), transition count
(adaptive arm), dead-window ms.

Noise tools (all print a `READY` line on startup, all take `--duration S` with 0
= until SIGTERM, all handle SIGTERM cleanly):

- `benchmarks/noise/cpu_hog` (C, built by scripts/setup.sh):
  `--threads N --mode spin|cache --size-mb M --nice N --duration S`
- `benchmarks/noise/gpu_burn.py` (run with `triton-env/bin/python`):
  `--vram-mb M --matmul-size N --duty PCT --duration S`
- `benchmarks/noise/cotenant.py`: second llama-server on port 8120 + a request
  loop. `--vram-profile full|reduced --qps F --duration S`

## 8. Tests

- `daemon/tests/` (C, `make -C daemon test`): EMA converge/spike, hysteresis
  enter/exit + deadband + inverted, dwell sustained/reset/exit-clear, pipeline
  end-to-end, state machine priority + each state's enter/exit, metric-unavailable
  handling, pidfile parser (missing/malformed/empty), state-3 foreign-process
  gate (A2), runqueue-latency trigger entry/exit/fallback/null. >= 14 tests.
- `tests/` (stdlib `unittest`, run `python3 -m unittest discover -s tests -v`):
  shm writer/reader roundtrip, profile rendering to argv, policy mapping,
  admission proxy unit behavior, stats math sanity, controller against a STUB
  server binary (a 20-line python http.server that answers /health and
  /completion), daemon --simulate integration (state transitions + shm byte).
- Tests MUST NOT require a GPU (use stub server + simulate mode).
