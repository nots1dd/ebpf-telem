# Architecture: Telemetry-Guided Adaptive LLM Serving on Constrained GPUs

## Design principles

The system adapts LLM serving to live hardware state, subject to four rules
that shaped every component:

- **Zero-cost actions first.** Most states act through levers that cost ~0 ms:
  admission control at a proxy (GPU contention), CPU affinity selection from
  per-core telemetry (CPU contention). No restart, no dead window.
- **Warm pool, not restarts.** When the GPU itself is the problem (VRAM
  pressure, thermal), the controller re-points a proxy to a *pre-spawned*
  llama-server with the fitting profile. Switch cost is one health check.
- **Availability as a first-class win.** On a 4 GB card, a static
  full-offload server cannot even start when a co-tenant holds VRAM; the
  adaptive system serves from a reduced-offload member. That is a binary,
  reproducible positive outcome, not a noise-level latency delta.
- **Measured claims only.** All comparisons are paired and interleaved
  (STATIC/ADAPTIVE alternating under identical noise) with bootstrap CIs and
  Wilcoxon p-values, so drift cannot masquerade as effect.

The telemetry spine: eBPF/perf + NVML -> EMA/hysteresis/dwell filtering ->
priority state machine -> one atomic state byte in shared memory.

## Runtime choice: llama.cpp

Alternatives considered:

| Runtime | Verdict on GTX 1650 (4 GB, Turing CC 7.5) |
|---|---|
| vLLM | Rejected: impractical in 4 GB VRAM (weights+KV+CUDA graphs+overhead), heavy deps, 30-60 s startup kills any switch latency budget |
| ONNX Runtime GenAI | Rejected: no serving-layer admission control, few runtime knobs, extra conversion step |
| Triton kernel dispatch | Rejected: requires a torch/vLLM-class runtime, and per-layer kernel choice has no lever on a bottleneck-bound GPU |
| llama.cpp | Chosen: CUDA build runs the 0.5B Q8 model at ~155 tok/s fully offloaded, 2 s cold start, small footprint, startup knobs sufficient for the warm pool |

## Components

```
Linux kernel                         GPU
eBPF sched_switch probe (CO-RE)      NVML: temp, clocks, throttle reasons,
/proc/stat runqueue + per-CPU busy   util, memory (incl. per-process),
perf_event_open LLC misses/refs      power (N/A on 1650 -> null)
        \                               /
         v                             v
        ebpf-telem-daemon (C)
        EMA(0.3) -> hysteresis -> dwell(3/5) -> priority state machine
             |                        \
   /dev/shm/ebpf-telem-state (u8)   results/telemetry.jsonl (50 ms rows)
             |
             v
        controller (Python stdlib)
        policy: state -> {proxy admission, proxy target, CPU affinity}
        warm pool: 3 pre-spawned llama-server profiles
             |
             v
        admission proxy :8100 -> pool member :8110/:8111/:8112
```

### States and actions

| State | Detection (eBPF/NVML only) | Action (cost) | Expected win |
|---|---|---|---|
| 0 HEALTHY | default | full profile, open admission | baseline |
| 1 CPU_CONTENTION | gate: watched pool CPU% >= 150 (of one core); injury: watched runqueue latency >= 5 ms or watched LLC miss >= 35% or legacy runq >= 12 & busy >= 90%; gateless when no pool registered | pin server to 3 least-loaded physical cores, contain hogs (0 ms) | keep CPU-side prompt/sampling throughput under host load |
| 2 VRAM_PRESSURE | free VRAM < 900 MB or other-proc VRAM > 1 GB | re-point to reduced-offload member (~0 ms, pre-warmed) | static full-offload cannot start / crashes; adaptive serves |
| 3 GPU_COMPUTE_CONTENDED | NVML util.gpu >= 90% sustained + foreign GPU process | admission := 1 at proxy (0 ms) | +44% useful throughput under SM contention (measured) |
| 4 THERMAL_THROTTLED | throttle reasons bits / temp >= 80 C / clock < 60% max under load | re-point to low-power member (0 ms) | lower power draw -> clocks/temp recover; sustained service |

Full definitions, thresholds, and per-flag reasoning:
[STATES_AND_PROFILES.md](STATES_AND_PROFILES.md). Controller internals:
[CONTROLLER.md](CONTROLLER.md).

## Verification plan (summary; details in docs/METHODOLOGY.md)

- 31 C unit tests (filters, state machine, pidfile) + 78 Python tests with a
  stub server and daemon `--simulate` mode: no GPU needed.
- Paired interleaved scenarios: baseline_overhead (telemetry overhead < 5%),
  cpu_contention, vram_pressure, gpu_contention, thermal, mixed.
- Every claim reported as paired delta + 95% bootstrap CI + Wilcoxon p.

## Amendments from live bring-up (measured, then fixed)

1. **Own-pool VRAM exclusion.** The daemon counted the warm pool's own VRAM as
   "foreign" and latched VRAM_PRESSURE. Fix: the controller publishes pool
   PIDs at fork time to `/dev/shm/ebpf-telem-exclude-pids`; the daemon
   re-reads it every NVML cycle (INTERFACES section 3a).
2. **Own-load is not contention.** State 3 fired on our own generation load
   (util.gpu hits ~100% while serving). Fix: GPU_COMPUTE_CONTENDED requires a
   foreign GPU process outside the exclusion set (amendment A2).
3. **Probes bypass admission control.** The proxy originally gated /health
   behind the admission semaphore; at limit=1 health polls convoyed behind
   in-flight requests and looked like dead windows. Only inference POSTs are
   gated now.
4. **Pin alone loses; pin + contain is parity; the bottleneck stays the GPU.**
   Pinning the server to 2 physical cores under an 8-thread hog was *worse*
   than doing nothing (fewer physical cores for 4 threads). Reserving 3 cores
   for the server and confining the hog to the remaining core restores parity,
   but no more: with the model fully offloaded, generation is GPU-bound, and
   LLC-targeted noise (cache-mode hog) cannot be fixed by affinity at all.
5. **Deterministic VRAM claim order.** Pool spawn is sequential in config
   order (full, reduced, lowpower) so the state-2-critical reduced member
   always wins scarce VRAM; concurrent spawning let lowpower steal it.
6. **Empirical VRAM sizing.** The vram_pressure grab is 3200 MB, not a naive
   3500: usable VRAM is ~3727 MiB after driver carve-out, so 3200 leaves
   ~460 MiB - too little for the full profile (~635 MiB, static fails as
   designed), enough for reduced (~335 MiB).
