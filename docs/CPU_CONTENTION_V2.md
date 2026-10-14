# CPU Contention v2: Attributed Metrics, Gated State, CPU-Inference Results

How the CPU-contention (cache-starved) state was reworked, why, and what the
measurements show. Hardware baseline: GTX 1650 (4 GB) + i5-11300H (4C/8T),
Arch Linux, kernel 7.1.8-zen.

## 1. The problem with the old state

The original CPU_CONTENTION state used system-wide signals only: runqueue
length and busy% from /proc/stat, plus system-wide LLC miss rate. Three
problems:

1. **It fired on irrelevant load.** Prefill and decode run entirely on the
   GPU (full offload, `-ngl 999`), so a busy host CPU barely matters - yet
   the state fired on any host load, and the actions (pinning, containment)
   had nothing to fix. The state described the *machine*, not *our server*.
2. **It couldn't distinguish injuries.** CPU-time starvation and LLC/DRAM
   poisoning look identical in runq/busy, but need different levers.
3. **The actions were silently broken** (see §4) - so even the sub-case that
   should have won showed parity.

## 2. The new metric stack (all attributed to the pool PIDs)

The controller already publishes the pool's PIDs to
`/dev/shm/ebpf-telem-exclude-pids` (for VRAM accounting). The daemon reuses
that set as its *watch set*, so every CPU metric is attributed to our own
server processes, not the machine in general.

| Metric | Source | Privilege | Meaning |
|---|---|---|---|
| `watched_cpu_pct` | `/proc/<pid>/stat` utime+stime deltas, trailing 500 ms window | none | is the server actually doing CPU compute? |
| `watched_llc_miss_pct` | `perf_event_open` per-PID (`pid=N, cpu=-1, exclude_kernel`) | none (same-UID per-process works at perf_event_paranoid=2) | is the server's own cache being thrashed? |
| `watched_runq_lat_ms` | eBPF `sched_wakeup`/`sched_switch` wakeup->on-CPU latency for watched TIDs | CAP_BPF | are server threads waiting for a CPU? |
| `foreign_hog_count` | /proc scan: foreign pids > 50% of a core over 300 ms | none | does a CPU hog exist, independent of our remediation? |

Reasoning per metric:

- **watched_cpu_pct is the gate.** Pure CPU inference (`-ngl 0 -t 4`) sustains
  200-400% of one core for seconds per request; GPU-bound decode stays under
  ~100% with only sub-500 ms prompt bursts. A 150% threshold *with a 500 ms
  sustained dwell* (`cpu_watch_enter_dwell_cycles = 10`) separates the two
  cleanly. This directly encodes "activate only when inference is happening
  on the CPU."
- **runqueue latency** answers "is the server waiting for a CPU?" in
  microseconds - the decision-grade version of what a ctx-switch counter can
  never tell you. (The ctx-switch rate remains telemetry-only.)
- **foreign_hog_count** exists because of a control-loop lesson: any injury
  signal our own remediation can silence (runq drops once the hog is
  contained) causes oscillation - enter, contain, signal clears, exit,
  restore, signal returns. A contained hog still runs at 100% of its
  allotted core, so its *existence* is remediation-proof.

## 3. The state logic

```
CPU_CONTENTION = dwell( GATE && INJURY )
  GATE   = watched_cpu_ema >= 150% sustained 500 ms   (exit < 75%)
           (empty watch set -> gate passes: standalone-daemon legacy mode)
  INJURY = watched runq-lat >= 5 ms
        OR watched LLC miss >= 35%
        OR (system runq >= 12 AND busy >= 90%)
        OR foreign_hog_count >= 1
exit     = gate closes OR all injuries clear   (standard 5-cycle dwell)
```

Config keys (daemon `--config`): `cpu_watch_busy_enter_pct`,
`cpu_watch_busy_exit_pct`, `cpu_watch_enter_dwell_cycles`,
`cpu_require_server_busy` (0 restores the old gateless behavior).

## 4. Bugs found and fixed on the way

| Bug | Symptom | Fix |
|---|---|---|
| Jiffy quantization | `watched_cpu_pct` per-10 ms-cycle readings quantized to multiples of ~100%/thread -> gate flicker, 9 transitions/20 s | trailing 500 ms window (`watch.c` ring buffer) |
| PID reuse | recycled pid contributed its whole lifetime's ticks (8119% rows) | first read after registration is baseline-only |
| Stale objects | Makefile lacked header deps -> struct mismatch -> SIGSEGV | objects depend on all headers |
| **Affinity is per-thread** | `sched_setaffinity(pid)` pins only the MAIN thread; hog workers and llama.cpp ggml workers kept running free - containment and the pin had never worked | governor now sets affinity for every TID in `/proc/<pid>/task/*` |
| Spawn-warmup flaps | pool members' model loading trips the gate before traffic starts | benign (pre-traffic, idempotent actions, 0 ms dead window); noted, not fixed |

The per-thread bug is the big one: it explains every earlier CPU-side
"parity" result - the levers had never actually engaged.

## 5. Testing with inference on the CPU (`cpu_inference` scenario)

`benchmarks/scenarios.py::cpu_inference` (run:
`bash scripts/run_benchmarks.sh cpu_inference --reps 3 --duration 20`):

- Static arm: bare `llama-server -ngl 0 -fa on -c 1024 -t 4` (pure CPU
  inference, ~32 tok/s uncontended).
- Adaptive arm: daemon + controller with a scenario-generated TOML whose
  profiles are all rewritten to `-ngl 0` (same CPU workload through the
  adaptive stack).
- Noise: `cpu_hog --threads 8 --mode spin` - pure CPU-time theft, the
  sub-case affinity can physically fix.
- Same paired interleaved protocol and statistics as every other scenario
  (docs/METHODOLOGY.md).

## 6. Results (this hardware, reps=3, 20 s arms)

| Scenario | Static | Adaptive | Delta | Verdict |
|---|---|---|---|---|
| cpu_inference (CPU inference + spin hog) | 4.8 tok/s | **26.7 tok/s** | +21.96, CI95 [21.0, 23.0] | **+456% - state works** |
| cpu_contention (GPU inference + cache hog) | 74.5 tok/s | 74.7 tok/s | +0.06, CI includes 0 | parity, correctly silent |

Evidence chain for *why* the win is real (manual isolation runs, CPU
inference under the spin hog):

| Phase | tok/s |
|---|---|
| server alone | 32-33 |
| hog free-running | 4.9-9.7 |
| hog contained (all threads) to 1 core | 27.8-28.1 |
| contained hog + server pinned | 27.7-27.8 |

Containment alone recovers ~87% of uncontended throughput; the pin adds
nothing on top (kept as belt-and-braces). Note the P3-vs-old-P3 contrast:
with the per-thread bug, "containment" changed nothing (3.4-4.2 tok/s).

During serving the state now enters once, holds steady, exits cleanly (the
foreign-hog injury is remediation-proof). Transitions logged before traffic
starts are pool-spawn warmup (model loading is legitimately CPU-heavy); they
cost 0 ms of dead time.

## 7. Honest limits

- The win is for the **time-theft** injury (spin hog). A cache-thrashing hog
  poisons the shared L3 from any core; affinity cannot fix that - the lever
  for that cell is resctrl/Intel CAT (L3 partitioning), which needs root.
- With the gate active, state 1 correctly stays silent during GPU-offloaded
  inference - so the legacy `cpu_contention` scenario now measures "no
  action, no harm" (parity), which is the intended behavior.
- Gate thresholds (150%/75%, 500 ms dwell) are tuned to this 4C/8T host;
  bigger hosts should rescale them (documented in STATES_AND_PROFILES.md).
- The eBPF runqueue-latency path is cap-gated (CAP_BPF); without caps the
  state works from /proc + per-PID perf alone, as in all runs above.
