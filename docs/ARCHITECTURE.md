# Architecture v2: Telemetry-Guided Adaptive LLM Serving on Constrained GPUs

## Why v2 exists

v1 (see DESIGN.md + docs/POSTMORTEM_V1.md) mapped telemetry states to
llama.cpp *startup* profiles and restarted the server on state change. Six
measured runs on the GTX 1650 showed: no reproducible benefit (deltas inside
run-to-run variance), because

1. the workload is GPU-bound, so CPU-side startup knobs change nothing (<2.5%
   profile spread at baseline and under contention);
2. the adaptation act itself (server restart, 3-4 s dead window) costs more
   than any profile could win back;
3. the benchmark methodology (whole-run A then whole-run B) had 6.7% drift,
   larger than any effect.

v2 keeps the telemetry spine (eBPF/perf + NVML -> EMA/hysteresis/dwell ->
priority state machine -> atomic state byte) and changes the *action side*:

- **Zero-cost actions first.** Most states act through levers that cost ~0 ms:
  admission control at a proxy (GPU contention), CPU affinity selection from
  per-core telemetry (CPU contention). No restart, no dead window.
- **Warm pool, not restarts.** When the GPU itself is the problem (VRAM
  pressure, thermal), the controller re-points a proxy to a *pre-spawned*
  llama-server with the fitting profile. Switch cost is one health check.
- **Availability as a first-class win.** On a 4 GB card, a static
  full-offload server cannot even start when a co-tenant holds VRAM; the
  adaptive system serves from a reduced-offload member. That is a binary,
  reproducible positive outcome, not a noise-level delta.
- **Methodology fix.** All comparisons are paired and interleaved
  (STATIC/ADAPTIVE alternating under identical noise) with bootstrap CIs and
  Wilcoxon p-values, so drift cannot masquerade as effect.

## Runtime choice: llama.cpp (kept, with reasoning)

Alternatives considered:

| Runtime | Verdict on GTX 1650 (4 GB, Turing CC 7.5) |
|---|---|
| vLLM | Rejected: impractical in 4 GB VRAM (weights+KV+CUDA graphs+overhead), heavy deps, 30-60 s startup kills any switch latency budget |
| ONNX Runtime GenAI | Rejected: no serving-layer admission control, few runtime knobs, extra conversion step |
| Triton kernel dispatch (v0) | Rejected by measurement (POSTMORTEM_V1): requires torch/vLLM-class runtime, and per-layer kernel choice has no lever on a bottleneck-bound GPU |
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

### States and actions (the core of v2)

| State | Detection (eBPF/NVML only) | Action (cost) | Expected win |
|---|---|---|---|
| 0 HEALTHY | default | full profile, open admission | baseline |
| 1 CPU_CONTENTION | runq >= 12 & busy >= 90% (or LLC miss >= 35%) | pin server to 2 least-loaded physical cores (0 ms) | recover CPU-side prompt/sampling throughput under host load |
| 2 VRAM_PRESSURE | free VRAM < 900 MB or other-proc VRAM > 1 GB | re-point to reduced-offload member (~0 ms, pre-warmed) | static full-offload cannot start / crashes; adaptive serves |
| 3 GPU_COMPUTE_CONTENDED | NVML util.gpu >= 90% sustained | admission := 1 at proxy (0 ms) | bounded P99 under overload (queueing control, cf. Clockwork) |
| 4 THERMAL_THROTTLED | throttle reasons bits / temp >= 80 C / clock < 60% max under load | re-point to low-power member (0 ms) | lower power draw -> clocks/temp recover; sustained service |

## Verification plan (summary; details in docs/METHODOLOGY.md)

- 14+ C unit tests (filters, state machine) + Python unittest suite with a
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
   This mirrors the v1 postmortem: CPU-side levers do not move a GPU-bound
   workload.
5. **Deterministic VRAM claim order.** Pool spawn is sequential in config
   order (full, reduced, lowpower) so the state-2-critical reduced member
   always wins scarce VRAM; concurrent spawning let lowpower steal it.
6. **Empirical VRAM sizing.** The vram_pressure grab is 3200 MB, not a naive
   3500: usable VRAM is ~3727 MiB after driver carve-out, so 3200 leaves
   ~460 MiB - too little for the full profile (~635 MiB, static fails as
   designed), enough for reduced (~335 MiB).
